"""Choice of regressors: all subsets, stepwise, lasso family, one covariate at a time, boosting, Bayesian averaging, extreme bounds, stability selection, random forest with shadows."""
import math
import numpy as np
from numba import njit
from scipy import special, stats
from .base import ModelError

NAME = {"best": "Best subset", "fwd": "Forward", "bwd": "Backward", "step": "Stepwise, both ways", "gets": "General to specific", "ocmt": "One covariate at a time (OCMT)", "lasso": "Lasso", "alasso": "Adaptive lasso", "enet": "Elastic net", "scad": "SCAD", "mcp": "MCP", "plug": "Lasso, theoretical penalty", "boost": "Boosting", "bma": "Bayesian averaging", "stab": "Stability selection", "forest": "Random forest with shadows"}
FAST = ("fwd", "bwd", "step", "best", "ocmt", "lasso", "alasso", "enet", "scad", "mcp", "plug", "boost", "gets")
IC = {"bic": "BIC", "aic": "AIC", "aicc": "AIC for short samples", "hq": "Hannan-Quinn", "ebic": "Extended BIC", "cv": "Cross validation in time order"}


class Data:
    """Dependent variable and candidates after the fixed terms are taken out; candidates in standard units."""

    def __init__(s, y, X, F):
        s.y0, s.X0, s.F = y, X, F
        s.n, s.p, s.kf = len(y), X.shape[1], F.shape[1]
        Q = np.linalg.qr(F / np.sqrt((F ** 2).mean(0)))[0] if s.kf else np.zeros((s.n, 0))
        s.y = y - Q @ (Q.T @ y)
        A = X - Q @ (Q.T @ X)
        s.sd = np.sqrt((A ** 2).mean(0))
        bad = s.sd < 1e-9 * np.sqrt((X ** 2).mean(0)) + 1e-300
        s.sd = np.where(bad, np.inf, s.sd)
        s.X = A / s.sd
        s.G, s.g, s.yy = s.X.T @ s.X / s.n, s.X.T @ s.y / s.n, float(s.y @ s.y) / s.n

    def fit(s, ix):
        ix = list(ix)
        if not ix:
            return np.zeros(0), s.yy * s.n
        X = s.X[:, ix]
        b = np.linalg.lstsq(X, s.y, rcond=1e-10)[0]
        return b, float(((s.y - X @ b) ** 2).sum())

    def crit(s, ssr, k, c="bic"):
        n, m = s.n, k + s.kf
        a = n * np.log(np.maximum(ssr, 1e-300) / n)
        if c == "aic":
            return a + 2 * m
        if c == "aicc":
            return a + 2 * m + 2 * m * (m + 1) / np.maximum(n - m - 1, 1e-3) if np.isscalar(m) else a + 2 * m + 2 * m * (m + 1) / np.maximum(n - m - 1, 1e-3)
        if c == "hq":
            return a + 2 * m * math.log(math.log(n))
        if c == "ebic":
            return a + m * math.log(n) + 2 * (special.gammaln(s.p + 1) - special.gammaln(k + 1) - special.gammaln(s.p - k + 1))
        return a + m * math.log(n)

    def t(s, ix):
        """t statistics with the fixed terms counted."""
        b, r = s.fit(ix)
        d = s.n - len(ix) - s.kf
        P = np.linalg.pinv(s.G[np.ix_(ix, ix)]) / s.n
        return b / np.sqrt(np.maximum(np.diag(P) * r / d, 1e-300)), d

    def cv(s, ix, folds=5):
        """Mean squared error of forecasts for later blocks, estimated on the periods before them."""
        h = np.linspace(int(.5 * s.n), s.n, folds + 1).astype(int)
        Z = np.column_stack([s.F, s.X0[:, list(ix)]])
        if not Z.shape[1]:
            return float(np.mean(s.y0[h[0]:] ** 2))
        Z = Z / np.sqrt((Z ** 2).mean(0))
        e = [s.y0[a:b] - Z[a:b] @ np.linalg.lstsq(Z[:a], s.y0[:a], rcond=1e-10)[0] for a, b in zip(h[:-1], h[1:])]
        return float(np.mean(np.concatenate(e) ** 2))


# ================================================================ subsets
@njit(cache=True)
def _sub(A, p, top, kmax):
    """Residual sum of squares of all subsets: the best few of each size, and the sum for every subset when p <= 20."""
    k = p
    S = np.zeros((p + 1, k + 1, k + 1))
    S[0] = A
    best = np.full((p + 1, top), np.inf)
    who = np.zeros((p + 1, top), np.int64)
    al = np.zeros(1 << p if p <= 20 else 1)
    best[0, 0] = A[k, k]
    al[0] = A[k, k]
    bit = np.zeros(p + 1, np.int64)
    d, g, m = 0, 0, 0
    while True:
        if g < p and d < kmax:
            M, N = S[d], S[d + 1]
            v = M[g, g]
            ok = v > 1e-9 * A[g, g]
            for i in range(g + 1, k + 1):
                f = M[g, i] / v if ok else 0.
                for j in range(i, k + 1):
                    N[i, j] = M[i, j] - f * M[g, j]
            d += 1
            bit[d] = g
            m |= 1 << g
            r = N[k, k]
            if p <= 20:
                al[m] = r
            if r < best[d, top - 1]:
                q = top - 1
                while q > 0 and best[d, q - 1] > r:
                    best[d, q] = best[d, q - 1]
                    who[d, q] = who[d, q - 1]
                    q -= 1
                best[d, q] = r
                who[d, q] = m
            g += 1
        else:
            if d == 0:
                break
            g = bit[d] + 1
            m &= ~(1 << bit[d])
            d -= 1
    return best, who, al


def bits(m):
    return [j for j in range(64) if (int(m) >> j) & 1]


def subsets(D, crit="bic", top=5):
    if D.p > 22:
        raise ModelError(f"All subsets of {D.p} candidates are too many. This method takes up to 22.")
    A = np.empty((D.p + 1,) * 2)
    A[:-1, :-1], A[-1, :-1], A[:-1, -1], A[-1, -1] = D.G, D.g, D.g, D.yy
    kx = min(D.p, D.n - D.kf - 3)
    b, w, al = _sub(A * D.n, D.p, top, kx)
    L = [(k, bits(w[k, q]), float(b[k, q])) for k in range(kx + 1) for q in range(top) if np.isfinite(b[k, q])]
    key = (lambda a: D.cv(a[1])) if crit == "cv" else (lambda a: D.crit(a[2], a[0], crit))
    i = min(L, key=key)
    return dict(ix=i[1], list=L, all=al)


def greedy(D, how="fwd", crit="bic", pin=.05, pout=.05, kmax=None):
    """Forward, backward or stepwise by a criterion, or by p-values when crit is 'p'."""
    kmax = min(kmax or D.p, D.p, max(D.n - D.kf - 5, 1))
    if how == "bwd" and D.p > D.n - D.kf - 5:
        raise ModelError("Backward selection needs more periods than candidates.")
    S = list(range(D.p)) if how == "bwd" else []
    f = lambda ix: D.cv(ix) if crit == "cv" else D.crit(D.fit(ix)[1], len(ix), crit)
    path, seen = [], set()
    c = None if crit == "p" else f(S)
    while True:
        mv = []
        if how != "bwd" and len(S) < kmax:
            for j in range(D.p):
                if j not in S and np.isfinite(D.sd[j]):
                    if crit == "p":
                        t, d = D.t(S + [j])
                        q = 2 * stats.t.sf(abs(t[-1]), d)
                        if q < pin:
                            mv.append((q, "in", j))
                    else:
                        mv.append((f(S + [j]), "in", j))
        rm = []
        if how != "fwd" and S:
            if crit == "p":
                t, d = D.t(S)
                q = 2 * stats.t.sf(np.abs(t), d)
                i = int(np.argmax(q))
                if q[i] > pout:
                    rm.append((q[i], "out", S[i]))
            else:
                rm += [(f([a for a in S if a != j]), "out", j) for j in S]
        if crit == "p":
            m = rm[0] if rm else min(mv) if mv else None
        else:
            m = min(mv + rm) if mv + rm else None
            if m and m[0] >= c - 1e-10:
                m = None
        if m is None:
            break
        S = S + [m[2]] if m[1] == "in" else [a for a in S if a != m[2]]
        c = m[0]
        path.append((m[1], m[2], m[0], len(S), D.fit(S)[1]))
        k = tuple(sorted(S))
        if k in seen:
            break
        seen.add(k)
    return dict(ix=sorted(S), path=path)


# ================================================================ penalised regression
@njit(cache=True)
def _cd(G, g, L, w, a, pen, gam, tol, it):
    """Coordinate descent on (1/2n)|y - Xb|² + penalty. pen 0: elastic net, 1: SCAD, 2: MCP."""
    p = len(g)
    B = np.zeros((len(L), p))
    b = np.zeros(p)
    r = g.copy()                                             # X'(y - Xb)/n
    for h in range(len(L)):
        for _ in range(it):
            mx = 0.
            for j in range(p):
                if w[j] == np.inf or G[j, j] <= 1e-12:
                    continue
                v = G[j, j]
                z = r[j] + v * b[j]
                l = L[h] * w[j]
                s = math.copysign(max(abs(z) - l * (a if pen == 0 else 1.), 0.), z)
                if pen == 0:
                    n = s / (v + l * (1 - a))
                elif pen == 1:
                    if abs(z) <= 2 * l:
                        n = s / v
                    elif abs(z) <= gam * l:
                        n = math.copysign(max(abs(z) - gam * l / (gam - 1), 0.), z) / (v - 1 / (gam - 1))
                    else:
                        n = z / v
                else:
                    n = s / (v - 1 / gam) if abs(z) <= gam * l else z / v
                d = n - b[j]
                if d != 0.:
                    b[j] = n
                    for i in range(p):
                        r[i] -= G[i, j] * d
                    mx = max(mx, abs(d))
            if mx < tol:
                break
        B[h] = b
    return B


def grid(D, w, a=1., K=80, eps=1e-3):
    m = np.max(np.abs(D.g) / np.where(np.isfinite(w), w, np.inf)) / max(a, .05)
    return m * np.logspace(0, math.log10(eps if D.n > D.p else .01), K)


def weights(D, gamma=1.):
    """Weights of the adaptive lasso from least squares, or ridge when the candidates are many."""
    lam = 0. if D.p < D.n / 3 else math.sqrt(math.log(D.p) / D.n)
    b = np.linalg.solve(D.G + (lam + 1e-8) * np.eye(D.p), D.g)
    return 1 / np.maximum(np.abs(b) ** gamma, 1e-8)


def penal(D, kind="lasso", crit="bic", a=.5, gamma=1., K=80, L=None):
    """Path of a penalised regression and its choice. Criteria use least squares on the chosen regressors."""
    w = weights(D, gamma) if kind == "alasso" else np.ones(D.p)
    w = np.where(np.isfinite(D.sd), w, np.inf)
    al = a if kind == "enet" else 1.
    L = grid(D, w, al, K) if L is None else L
    pen, gm = {"scad": (1, 3.7), "mcp": (2, 3.)}.get(kind, (0, 0.))
    B = _cd(D.G, D.g, L, w, al, pen, gm, 1e-8, 2000)
    k = (B != 0).sum(1)
    ok = k <= min(D.p, D.n - D.kf - 5)
    if crit == "cv":
        h = np.linspace(int(.5 * D.n), D.n, 6).astype(int)
        E = np.zeros(len(L))
        for u, v in zip(h[:-1], h[1:]):
            d = Data(D.y0[:u], D.X0[:u], D.F[:u])
            if kind == "alasso":
                w = np.where(np.isfinite(d.sd), weights(d, gamma), np.inf)
            else:
                w = np.where(np.isfinite(d.sd), 1., np.inf)
            b = _cd(d.G, d.g, L, w, al, pen, gm, 1e-7, 1000) / d.sd
            f = np.linalg.lstsq(D.F[:u], D.y0[:u, None] - D.X0[:u] @ b.T, rcond=None)[0] if D.kf else np.zeros((0, len(L)))
            E += ((D.y0[u:v, None] - D.X0[u:v] @ b.T - D.F[u:v] @ f) ** 2).sum(0)
        c = E / (D.n - h[0])
    else:
        memo = {}
        c = np.empty(len(L))
        for i in range(len(L)):
            s = tuple(np.flatnonzero(B[i]))
            if s not in memo:
                memo[s] = D.crit(D.fit(s)[1], len(s), crit) if ok[i] else np.inf
            c[i] = memo[s]
    i = int(np.argmin(np.where(ok, c, np.inf)))
    return dict(ix=list(np.flatnonzero(B[i])), L=L, B=B, c=c, i=i, k=k, b=B[i] / D.sd)


def plugin(D, c=1.1, lags=0):
    """Rigorous lasso: penalty from theory with loadings robust to changing variance and autocorrelation (Belloni, Chen, Chernozhukov and Hansen 2012)."""
    n, p = D.n, D.p
    l = c * stats.norm.isf(.1 / math.log(max(n, 3)) / (2 * p)) / math.sqrt(n)
    e = D.y
    w = np.ones(p)
    for _ in range(15):
        u = D.X * e[:, None]
        v = (u ** 2).mean(0)
        for j in range(1, lags + 1):
            v = v + 2 * (1 - j / (lags + 1)) * (u[j:] * u[:-j]).sum(0) / n
        q = np.sqrt(np.maximum(v, 1e-12))
        b = _cd(D.G, D.g, np.array([l]), np.where(np.isfinite(D.sd), q, np.inf), 1., 0, 0., 1e-9, 3000)[0]
        ix = np.flatnonzero(b)
        b0, r = D.fit(ix)
        e = D.y - D.X[:, ix] @ b0
        if np.allclose(q, w, rtol=1e-5):
            break
        w = q
    return dict(ix=list(ix), lam=l, load=q)


def ocmt(D, p=.05, d1=1., d2=2.):
    """One covariate at a time with multiple testing (Chudik, Kapetanios and Pesaran 2018)."""
    c1, c2 = (float(stats.norm.isf(p / (2 * D.p ** d))) for d in (d1, d2))
    S, stages = [], []
    while True:
        T = np.full(D.p, np.nan)
        for j in range(D.p):
            if j not in S and np.isfinite(D.sd[j]) and D.n - len(S) - D.kf > 4:
                t, d = D.t(S + [j])
                T[j] = t[-1]
        new = [int(j) for j in np.flatnonzero(np.abs(T) > (c1 if not S else c2))]
        stages.append((T, c1 if not S else c2, new))
        if not new or len(S) + len(new) > D.n - D.kf - 8:
            break
        S = sorted(S + new)
    return dict(ix=S, stages=stages)


def boost(D, nu=.1, mx=400):
    """Boosting of single regressors with the AICc stopping rule (Bühlmann 2006)."""
    n = D.n
    u, b = D.y.copy(), np.zeros(D.p)
    ok = np.isfinite(D.sd)
    H = np.zeros((n, n))                                     # what the fit does to y
    B, C, W = [b.copy()], [math.log(float(u @ u) / n) + 1 + 2 * (D.kf + 1) / max(n - D.kf - 2, 1)], []
    for _ in range(mx):
        c = np.where(ok, D.X.T @ u / n, 0)
        j = int(np.argmax(np.abs(c)))
        b[j] += nu * c[j]
        u -= nu * c[j] * D.X[:, j]
        x = D.X[:, j]
        H += nu / n * np.outer(x, x - x @ H)
        t = np.trace(H) + D.kf
        if t > n - 5:
            break
        B.append(b.copy())
        W.append(j)
        C.append(math.log(float(u @ u) / n) + (1 + t / n) / (1 - (t + 2) / n))
    C[0] = math.log(D.yy) + (1 + D.kf / n) / (1 - (D.kf + 2) / n)
    i = int(np.argmin(C))
    return dict(ix=sorted(set(W[:i])), B=np.array(B), c=np.array(C), i=i, b=B[i] / D.sd)


# ================================================================ Bayesian model averaging
GP = {"uip": "Unit information, g = n", "bric": "Largest of n and p²", "ric": "Risk inflation, g = p²", "hq": "Hannan-Quinn, g = ln(n)³", "bic": "BIC approximation"}
MP = {"unif": "All models alike", "beta": "All sizes alike (Ley and Steel 2009)"}


def bma(D, gp="uip", mp="beta", al=None, draws=30000, seed=1, keep=1500):
    """Posterior probabilities of the models with Zellner's prior. All models up to 18 candidates, otherwise a random walk over models."""
    n, p = D.n - D.kf, D.p
    g = {"uip": D.n, "bric": max(D.n, p * p), "ric": p * p, "hq": math.log(D.n) ** 3}.get(gp, D.n)
    lp = (lambda k: -special.gammaln(p + 2) + special.gammaln(k + 1) + special.gammaln(p - k + 1)) if mp == "beta" else (lambda k: np.zeros(np.shape(k)))
    tss = D.yy * D.n

    def lm(ssr, k):
        if gp == "bic":
            return -.5 * (D.n * np.log(np.maximum(ssr, 1e-300) / tss) + k * math.log(D.n)) + lp(k)
        return .5 * (n - k) * math.log(1 + g) - .5 * n * np.log(1 + g * np.maximum(ssr, 1e-300) / tss) + lp(k)
    if p <= 18:
        al = subsets(D)["all"] if al is None or len(al) != 1 << p else al
        M = np.arange(1 << p)
        k = np.zeros(1 << p, int)
        for j in range(p):
            k += (M >> j) & 1
        ok = k <= D.n - D.kf - 3
        l = np.where(ok, lm(np.where(ok, al, tss), k), -np.inf)
        P = np.exp(l - l.max())
        P /= P.sum()
        pip = np.array([P[((M >> j) & 1) == 1].sum() for j in range(p)])
        size = np.bincount(k, P, p + 1)
        o = np.argsort(-P)[:keep]
        mod, pr, exact = [bits(M[i]) for i in o], P[o], True
    else:
        rng = np.random.default_rng(seed)
        S = greedy(D, "fwd", "bic")["ix"]
        memo = {}

        def val(s):
            if s not in memo:
                ix = list(s)
                if ix:
                    b = np.linalg.lstsq(D.G[np.ix_(ix, ix)], D.g[ix], rcond=1e-10)[0]
                    r = D.n * max(D.yy - float(b @ D.g[ix]), 1e-300)
                else:
                    r = tss
                memo[s] = float(lm(r, len(ix)))
            return memo[s]
        s = frozenset(S)
        v = val(s)
        cnt = {}
        for i in range(draws):
            j = int(rng.integers(p))
            q = s ^ {j}
            if s and len(s) < p and rng.random() < .4:       # exchange one inside for one outside
                a = list(s)[int(rng.integers(len(s)))]
                o = [z for z in range(p) if z not in s]
                q = (s - {a}) | {o[int(rng.integers(len(o)))]}
            if len(q) <= D.n - D.kf - 5:
                w = val(q)
                if math.log(rng.random() + 1e-300) < w - v:
                    s, v = q, w
            if i > draws // 6:
                cnt[s] = cnt.get(s, 0) + 1
        K = list(cnt)
        l = np.array([memo[a] for a in K])
        P = np.exp(l - l.max())
        P /= P.sum()
        pip = np.array([sum(q for a, q in zip(K, P) if j in a) for j in range(p)])
        size = np.bincount([len(a) for a in K], P, p + 1)
        o = np.argsort(-P)[:keep]
        c = np.array([cnt[K[i]] for i in o], float)
        mod, pr, exact = [sorted(K[i]) for i in o], P[o], float(np.corrcoef(c, P[o])[0, 1]) if len(o) > 2 and c.std() > 0 else np.nan
    sh = 1. if gp == "bic" else g / (1 + g)
    m1, m2, pos = np.zeros(p), np.zeros(p), np.zeros(p)
    for ix, w in zip(mod, pr / pr.sum()):
        if not ix:
            continue
        b, r = D.fit(ix)
        V = np.linalg.pinv(D.G[np.ix_(ix, ix)]) / D.n
        s2 = (r if gp == "bic" else tss * (1 + g * r / tss) / (1 + g)) / max(n - (len(ix) if gp == "bic" else 0), 1)
        b = b * sh
        m1[ix] += w * b
        m2[ix] += w * (b * b + sh * s2 * np.diag(V))
        pos[ix] += w * (b > 0)
    with np.errstate(all="ignore"):
        cp = np.where(pip > 1e-8, pos / np.minimum(pip, 1), np.nan)
    return dict(ix=[j for j in range(p) if pip[j] > .5], pip=pip, mean=m1 / D.sd, sd=np.sqrt(np.maximum(m2 - m1 ** 2, 0)) / D.sd, pos=np.clip(cp, 0, 1), models=mod, prob=pr, size=size, exact=exact, g=g)


# ================================================================ robustness and resampling
def ebounds(D, k=(1, 2, 3), most=1500, seed=1):
    """Extreme bounds (Leamer 1985) and the distribution of Sala-i-Martin (1997): each candidate with every small set of the others."""
    import itertools
    rng = np.random.default_rng(seed)
    out = []
    for j in range(D.p):
        o = [a for a in range(D.p) if a != j]
        C = []
        for q in k:
            if q <= len(o):
                N = math.comb(len(o), q)
                if N <= most // len(k):
                    C += [list(c) for c in itertools.combinations(o, q)]
                else:
                    C += [sorted(rng.choice(o, q, replace=False)) for _ in range(most // len(k))]
        if not C:
            C = [[]]
        B, S, W = [], [], []
        for q in sorted({len(c) for c in C}):
            I = np.array([[j] + c for c in C if len(c) == q])
            G = D.G[I[:, :, None], I[:, None, :]]
            g = D.g[I]
            P = np.linalg.inv(G + 1e-10 * np.eye(q + 1))
            b = np.einsum("aij,aj->ai", P, g)
            r = np.maximum(D.yy - (b * g).sum(1), 1e-300)
            d = D.n - D.kf - q - 1
            B.append(b[:, 0])
            S.append(np.sqrt(P[:, 0, 0] * r / d))
            W.append(-D.n / 2 * np.log(r) - (q + 1) * math.log(D.n) / 2)
        B, S, W = np.concatenate(B) / D.sd[j], np.concatenate(S) / D.sd[j], np.concatenate(W)
        w = np.exp(W - W.max())
        w /= w.sum()
        z = stats.norm.cdf(B / S)
        m, v = w @ B, w @ S ** 2
        nc = float(stats.norm.cdf(m / math.sqrt(v)))
        gc = float(w @ z)
        out.append(dict(lo=float((B - 2 * S).min()), hi=float((B + 2 * S).max()), mean=float(m), sd=float(math.sqrt(v)), sig=float(np.mean(np.abs(B / S) > 1.96)), pos=float(np.mean(B > 0)), cdf=max(nc, 1 - nc), cdfg=max(gc, 1 - gc), n=len(B), B=B))
    return out


def stability(D, B=100, q=None, cut=.7, seed=1, K=50):
    """Lasso on half samples made of blocks (Meinshausen and Bühlmann 2010). q: mean number chosen, which bounds the false choices by q²/((2 cut - 1) p)."""
    rng = np.random.default_rng(seed)
    w = np.where(np.isfinite(D.sd), 1., np.inf)
    L = grid(D, w, 1., K, 5e-3)
    q = q or max(1, int(round(math.sqrt(.8 * D.p * (2 * cut - 1) * 1.5))))
    F = np.zeros((K, D.p))
    H = np.zeros(D.p)
    l = max(2, int(round(D.n ** (1 / 3))))
    bl = np.array_split(np.arange(D.n), max(4, D.n // l))
    for _ in range(B):
        ix = np.sort(np.concatenate([bl[i] for i in rng.choice(len(bl), len(bl) // 2, replace=False)]))
        d = Data(D.y0[ix], D.X0[ix], D.F[ix])
        S = _cd(d.G, d.g, L, np.where(np.isfinite(d.sd), 1., np.inf), 1., 0, 0., 1e-6, 500) != 0
        F += S
        i = np.flatnonzero(S.sum(1) >= q)
        H += S[i[0]] if len(i) else S[-1]
    H /= B
    return dict(ix=[j for j in range(D.p) if H[j] >= cut], freq=H, path=F / B, L=L, q=q, cut=cut, bound=q * q / ((2 * cut - 1) * D.p))


def boruta(D, runs=15, trees=120, seed=1):
    """Random forest against shuffled copies of the candidates (Kursa and Rudnicki 2010). A candidate is kept when it beats the best copy often."""
    from sklearn.ensemble import RandomForestRegressor
    rng = np.random.default_rng(seed)
    X = D.X[:, np.isfinite(D.sd)]
    at = np.flatnonzero(np.isfinite(D.sd))
    H, I, M = np.zeros(X.shape[1]), [], []
    l = max(1, int(round(D.n ** (1 / 3))))
    for r in range(runs):
        Z = np.column_stack([X[np.concatenate([np.arange(s, min(s + l, D.n)) for s in rng.permutation(np.arange(0, D.n, l))]), j] for j in range(X.shape[1])])
        f = RandomForestRegressor(trees, min_samples_leaf=3, max_features=.34, random_state=int(rng.integers(1 << 30)), n_jobs=1).fit(np.column_stack([X, Z]), D.y).feature_importances_
        a, b = f[:X.shape[1]], f[X.shape[1]:].max()
        H += a > b
        I.append(a)
        M.append(b)
    p = stats.binom.sf(H - 1, runs, .5) * X.shape[1]
    hits, imp, pv = np.zeros(D.p), np.zeros(D.p), np.ones(D.p)
    hits[at], imp[at], pv[at] = H / runs, np.mean(I, 0), np.minimum(p, 1)
    return dict(ix=[j for j in range(D.p) if pv[j] < .05], hits=hits, imp=imp, p=pv, shadow=float(np.mean(M)))


def gets(D, p=.05, most=30):
    from . import gets as S
    if D.p > D.n - D.kf - 8:
        raise ModelError("General to specific needs more periods than candidates.")
    Z = np.column_stack([D.F, D.X0])
    r = S.search(S.Est(D.y0, Z), p, .05, keep=list(range(D.kf)), empty=True, most=most)
    b = r.get("best")
    if b is None:
        raise ModelError("The search found no final model.")
    return dict(ix=[j - D.kf for j in b["ix"] if j >= D.kf], paths=len(r["paths"]), count=r["count"])


def choose(D, m, x):
    """Runs one method with the options of the page."""
    c = x["crit"]
    if m == "best":
        return subsets(D, c) if D.p <= 22 else dict(greedy(D, "step", c), note="more than 22 candidates, so the search is stepwise")
    if m in ("fwd", "bwd", "step"):
        return greedy(D, m, "p" if x["by"] == "p" else c, x["p"], x["p"])
    if m == "gets":
        return gets(D, x["p"], 12 if x.get("quick") else 40)
    if m == "ocmt":
        return ocmt(D, x["p"], 1., x["d2"])
    if m in ("lasso", "alasso", "enet", "scad", "mcp"):
        return penal(D, m, c, x["mix"], x["gam"])
    if m == "plug":
        return plugin(D, lags=x["bw"] if x["vce"] == "hac" else 0)
    if m == "boost":
        return boost(D, x["nu"], 200 if x.get("quick") else 400)
    if m == "bma":
        return bma(D, x["gp"], x["mp"], seed=x["seed"])
    if m == "stab":
        return stability(D, x["Bs"], cut=x["cut"], seed=x["seed"])
    if m == "forest":
        return boruta(D, seed=x["seed"])
    raise ModelError(m)


def outsample(D, ms, x, first, every=6, cb=None):
    """One-step forecasts. The regressors are chosen again every few periods with the data known then; least squares on the chosen ones is updated every period."""
    n = D.n
    T = np.arange(first, n)
    x = dict(x, quick=True)
    F = {m: np.full(len(T), np.nan) for m in list(ms) + ["all", "none"]}
    N = {m: [] for m in ms}
    Z = np.column_stack([D.F, D.X0])
    sc = np.sqrt((Z ** 2).mean(0))
    Z = Z / np.where(sc > 0, sc, 1)

    def step(ix, a):
        c = list(range(D.kf)) + [D.kf + j for j in ix]
        for t in range(a, min(a + every, n)):
            yield t - first, Z[t, c] @ np.linalg.lstsq(Z[:t, c], D.y0[:t], rcond=1e-9)[0] if c else 0.
    A = np.arange(first, n, every)
    for i, a in enumerate(A):
        d = Data(D.y0[:a], D.X0[:a], D.F[:a])
        for m in ms:
            try:
                ix = choose(d, m, x)["ix"]
            except (ModelError, np.linalg.LinAlgError, ValueError):
                ix = []
            N[m].append(ix)
            for j, v in step(ix, a):
                F[m][j] = v
        for m, ix in (("all", range(D.p)), ("none", [])):
            if m == "none" or D.p + D.kf < a - 3:
                for j, v in step(list(ix), a):
                    F[m][j] = v
        if cb:
            cb((i + 1) / len(A))
    return T, {k: v for k, v in F.items() if np.isfinite(v).all()}, N, A


def resample(D, ms, x, B=40, seed=1, null=False, cb=None):
    """How often each candidate is chosen in samples made of blocks. null: the dependent variable has nothing to do with the candidates."""
    rng = np.random.default_rng(seed)
    l = max(2, int(round(D.n ** (1 / 3))))
    x = dict(x, quick=True)
    O = {m: np.zeros(D.p) for m in ms}
    K = {m: 0 for m in ms}
    fx = D.y0 - D.y
    for i in range(B):
        ix = np.concatenate([np.arange(a, a + l) for a in rng.integers(0, D.n - l + 1, -(-D.n // l))])[:D.n]
        d = Data(fx + D.y[ix], D.X0, D.F) if null else Data(D.y0[ix], D.X0[ix], D.F[ix])
        for m in ms:
            try:
                O[m][choose(d, m, x)["ix"]] += 1
                K[m] += 1
            except (ModelError, np.linalg.LinAlgError, ValueError):
                pass
        if cb:
            cb((i + 1) / B)
    return {m: v / max(K[m], 1) for m, v in O.items()}


def double(D, x):
    """Effect of each candidate with controls chosen twice, for the dependent variable and for the candidate (Belloni, Chernozhukov and Hansen 2014). Inference that allows for the choice."""
    from .lsq import LS
    lg = x["bw"] if x["vce"] == "hac" else 0
    out = []
    for j in range(D.p):
        o = [a for a in range(D.p) if a != j]
        s = set()
        if o:
            for y in (D.y0, D.X0[:, j]):
                d = Data(y, D.X0[:, o], D.F)
                if d.yy > 1e-14:
                    s |= {o[a] for a in plugin(d, lags=lg)["ix"]}
        ix = [j] + sorted(s)
        try:
            m = LS(D.y0, np.column_stack([D.X0[:, ix], D.F]), None, x["vce"], x["bw"] if x["vce"] == "hac" else None)
            out.append((m.b[0], m.se[0], m.p[0], sorted(s)))
        except ModelError:
            out.append((np.nan, np.nan, np.nan, sorted(s)))
    return out
