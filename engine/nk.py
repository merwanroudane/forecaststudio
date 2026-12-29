"""Tools for asymmetric ARDL models: bootstrap tests of symmetry, bootstrap standard errors, thresholds with confidence sets,
signed innovations, local projections, drift protocol, moving windows, restrictions side by side."""
import numpy as np
from numba import njit, prange
from scipy import stats
from . import ardl as A
from .base import ModelError
from .lsq import LS


# ================================================================ samples made by a model
@njit(parallel=True, cache=True)
def _ysim(y, W, F, case, p, q, start, l0, b, u, IX, S):
    """Samples of y made recursively by the error correction form with coefficients b; the regressors are kept."""
    T, m = W.shape
    out = np.empty((IX.shape[0], T))
    # part that does not depend on y
    z = np.zeros(T)
    for t in range(start, T):
        v, c = 0., 1 + m
        for j in range(m):
            v += b[1 + j] * (W[t - 1, j] if q[j] else W[t, j])
        if case >= 4:
            v += b[c] * (t + 1)
            c += 1
        if case >= 2:
            v += b[c]
            c += 1
        c += p - 1
        for j in range(m):
            for l in range(l0, q[j]):
                v += b[c] * (W[t - l, j] - W[t - l - 1, j])
                c += 1
        for j in range(F.shape[1]):
            v += b[c] * F[t, j]
            c += 1
        z[t] = v
    o = 1 + m + (case >= 4) + (case >= 2)
    for g in prange(IX.shape[0]):
        ys = y.copy()
        for t in range(start, T):
            v = z[t] + b[0] * ys[t - 1] + S[g, t - start] * u[IX[g, t - start]]
            for l in range(1, p):
                v += b[o + l - 1] * (ys[t - l] - ys[t - l - 1])
            ys[t] = ys[t - 1] + v
        out[g] = ys
    return out


@njit(cache=True)
def _wq(P, b, s2, R):
    if not s2 > 0:
        return np.nan
    d = R @ b
    return d @ np.linalg.solve(R @ P @ R.T, d) / s2


@njit(parallel=True, cache=True)
def _walds(Y, W, F, case, p, q, start, l0, H, RR, ptr, vce, bw, prim):
    """Coefficients (first K columns), then the Wald statistics of the stacked restrictions RR on the free coefficients.
    prim: rows (i, j) of two parts whose equality is also tested in the static regression with a trend."""
    n, m = Y.shape[1] - start, W.shape[1]
    K = 1 + m + (case >= 4) + (case >= 2) + p - 1 + (q.sum() - l0 * m) + F.shape[1]
    nq = len(ptr) - 1
    out = np.full((Y.shape[0], K + nq + (1 if len(prim) else 0)), np.nan)
    for g in prange(Y.shape[0]):
        Z, d = A.design(Y[g], W, F, case, p, q, start, l0)
        if len(H):
            Z = Z @ H
        P, ok = A._inv(Z.T @ Z)
        if not ok:
            continue
        b = P @ (Z.T @ d)
        u = d - Z @ b
        s2 = u @ u / (n - len(b))
        V = P * s2
        if vce:
            V = A._meat(Z, u, P, vce, bw)
        out[g, :K] = H @ b if len(H) else b
        for i in range(nq):
            out[g, K + i] = _wq(V, b, 1., RR[ptr[i]:ptr[i + 1]])
        if len(prim):
            out[g, K + nq] = _prim(Z[:, 0], W, F, start, prim)
    return out


@njit(cache=True)
def _prim(yl, W, F, start, prim):
    """Cho (2026): Wald statistic of equal long-run coefficients in the static regression of y(-1) on the lagged parts, a trend and a constant."""
    n, m, f = len(yl), W.shape[1], F.shape[1]
    X = np.empty((n, m + 2 + f))
    X[:, :m] = W[start - 1:start - 1 + n]
    for i in range(n):
        X[i, m], X[i, m + 1] = i + 1., 1.
    X[:, m + 2:] = F[start - 1:start - 1 + n]
    P, ok = A._inv(X.T @ X)
    if not ok:
        return np.nan
    b = P @ (X.T @ yl)
    u = yl - X @ b
    R = np.zeros((len(prim), X.shape[1]))
    for i in range(len(prim)):
        R[i, prim[i, 0]], R[i, prim[i, 1]] = 1., -1.
    return _wq(P, b, u @ u / n, R)


def _resid(M, H0, unres=False):
    """Coefficients under the free basis H0 (None: the model itself) and centred residuals, rescaled for the coefficients used."""
    Z = M.Z if H0 is None else M.Z @ H0
    s = np.maximum(np.abs(Z).max(0), 1e-300)
    b = np.linalg.lstsq(Z / s, M.d, rcond=None)[0] / s
    e = M.d - Z @ b if not unres else M.ls.e
    k = Z.shape[1] if not unres else M.res.k
    return (b if H0 is None else H0 @ b), (e - e.mean()) * np.sqrt(M.n / max(M.n - k, 1))


VC = {"ols": 0, "hc1": 1, "hc3": 2, "hac": 3}


def _ceil(n):
    return int(np.ceil(4 * (n / 100) ** (2 / 9)))


def _bw(M):
    return int(np.floor(4 * (M.n / 100) ** (2 / 9))) if M.ls.bw is None else int(M.ls.bw)


def _H(M):
    return getattr(M.ls, "H", A.NOH)


def symtests(M):
    """Hypotheses of symmetry: (variable, text, restriction on the full coefficients, key). The first block takes all split variables together."""
    k, pr, Q = M.ls.k, M.pairs(), []

    def row(p, m):
        v = np.zeros(k)
        v[list(p)] += 1
        v[list(m)] -= 1
        return v

    def sets(J):
        C = list(zip(J[:-1], J[1:]))
        L = {"lr": [row([1 + a], [1 + b]) for a, b in C]}
        if all(M.ldw[j] for j in J):
            L["add"] = [row(M.ldw[a], M.ldw[b]) for a, b in C]
            if len({len(M.ldw[j]) for j in J}) == 1:
                L["pair"] = [row([i], [j]) for a, b in C for i, j in zip(M.ldw[a], M.ldw[b])]
            if not M.uncond:
                L["imp"] = [row(M.ldw[a][:1], M.ldw[b][:1]) for a, b in C]
            if "pair" in L:
                L["all"] = L["lr"] + L["pair"]
        return L
    T = {"lr": "Long run: same coefficients", "add": "Short run: same sum of the coefficients", "pair": "Short run: every coefficient equal", "imp": "Short run: same effect in the first period", "all": "Long run and short run together"}
    G = [(v, sets(J)) for v, J in pr]
    if len(G) > 1:
        G = [("All split variables", {a: sum((L[a] for _, L in G), []) for a in T if all(a in L for _, L in G)})] + G
    for v, L in G:
        for a in T:
            if a in L:
                if a in ("pair", "imp") and len(L["add"]) == len(L["pair" if "pair" in L else "add"]):
                    continue                                # one short-run term: the same test as the sum
                Q.append((v, T[a], np.array(L[a]), a))
    return Q


def symboot(M, reps=499, seed=1, scheme="gs", how=None, null="own", blk=0, resid=None, cb=None):
    """Bootstrap p-values of the tests of symmetry. scheme: 'gs' recursive wild bootstrap, residuals under the null (Golitsis and Szamosi 2026);
    'syg' resampled residuals of the free model, draws without adjustment replaced (Shin, Yu and Greenwood-Nimmo 2014); 'cho' resampled residuals of the linear model (Cho 2026)."""
    how = how or {"gs": "wild", "syg": "iid", "cho": "iid"}[scheme]
    unres = (resid == "free") if resid else scheme == "syg"
    null = "linear" if scheme == "cho" else null
    H, Q = _H(M), symtests(M)
    k = M.ls.k
    keep = [q for q in Q if np.linalg.matrix_rank(q[2] @ (H if len(H) else np.eye(k)), 1e-9) == len(q[2])]
    out, rng = [], np.random.default_rng(seed)
    vce, bw = VC[M.ls.vce], _bw(M)
    Bf = H if len(H) else np.eye(k)
    prim = np.zeros((0, 2), np.int64)
    if M.case >= 4 and not M.rest.get("lr"):
        prim = np.array([(a, b) for _, J in M.pairs() for a, b in zip(J[:-1], J[1:])], np.int64)
    from .lsq import basis

    def run(R0, tests, pr):
        h, _ = basis(R0 @ Bf)
        b, e = _resid(M, Bf @ h, unres)
        RR = np.vstack([q[2] @ Bf for q in tests])
        ptr = np.r_[0, np.cumsum([len(q[2]) for q in tests])]
        D, tr = [], 0
        while sum(map(len, D)) < reps and tr < 8:
            IX, S = A.draws(M.n, reps, how, blk, rng)
            Y = _ysim(M.y, M.W, M.F, M.case, M.p, M.q, M.start, M.l0, b, e, IX, S)
            X = _walds(Y, M.W, M.F, M.case, M.p, M.q, M.start, M.l0, H, RR, ptr, vce, bw, pr)
            X = X[np.isfinite(X).all(1)]
            D.append(X[X[:, 0] < -1e-4] if scheme == "syg" else X)
            tr += 1
        X = np.vstack(D)[:reps, k:]
        ob = _walds(M.y[None], M.W, M.F, M.case, M.p, M.q, M.start, M.l0, H, RR, ptr, vce, bw, pr)[0, k:]
        return X, ob
    lin = np.vstack([q[2] for q in keep if q[3] == "all" or q[3] == "lr"]) if keep else None
    if null == "linear" and keep:
        X, ob = run(lin, keep, prim)
        R = [(X[:, i], ob[i]) for i in range(len(keep))]
        P = (X[:, -1], ob[-1]) if len(prim) else None
    else:
        R, P = [], None
        for i, q in enumerate(keep):
            X, ob = run(q[2], [q], prim if q[3] == "lr" and P is None else prim[:0])
            R.append((X[:, 0], ob[0]))
            if X.shape[1] > 1:
                P = X[:, 1], ob[1]
            if cb:
                cb((i + 1) / len(keep))
    for (v, t, r, key), (d, s) in zip(keep, R):
        w = M.ls.wald(r)
        out.append(dict(Variable=v, Null=t, key=key, W=float(s), df=len(r), pchi=float(stats.chi2.sf(s, len(r))), pF=w["p"], pb=float((1 + (d >= s).sum()) / (1 + len(d))), cv=np.quantile(d, [.9, .95, .99]), draws=d))
    if P:
        d, s = P
        out.append(dict(Variable=out[0]["Variable"], Null="Long run, static equation with a trend", key="prim", W=float(s), df=len(prim), pchi=np.nan, pF=np.nan, pb=float((1 + (d >= s).sum()) / (1 + len(d))), cv=np.quantile(d, [.9, .95, .99]), draws=d))
    return dict(rows=out, vce=M.ls.vce, how=how, null=null, B=reps)


def modelboot(M, reps=999, seed=1, how="iid", blk=0):
    """Samples made by the estimated model. Returns the coefficients of every sample in which y adjusts to the long run."""
    rng, H = np.random.default_rng(seed), _H(M)
    b, e = _resid(M, H if len(H) else None)
    IX, S = A.draws(M.n, reps, how, blk, rng)
    Y = _ysim(M.y, M.W, M.F, M.case, M.p, M.q, M.start, M.l0, b, e, IX, S)
    B = _walds(Y, M.W, M.F, M.case, M.p, M.q, M.start, M.l0, H, np.zeros((0, len(b))), np.zeros(1, np.int64), 0, 0, np.zeros((0, 2), np.int64))
    ok = np.isfinite(B).all(1) & (B[:, 0] < 0) & (B[:, 0] > -2)
    return B[ok].T, float(ok.mean())


def longboot(M, B, level=.95):
    """Bootstrap standard errors and percentile intervals of the long-run coefficients and of the differences between the parts."""
    a, R = .5 - level / 2, []
    th = -B[1:1 + M.m] / B[0]
    L = M.longrun()

    def add(n, est, d):
        q = np.quantile(d, [.25, .75])
        R.append(dict(name=n, b=float(est), se=float(d.std(ddof=1)), rob=float((q[1] - q[0]) / 1.349), lo=float(np.quantile(d, a)), hi=float(np.quantile(d, 1 - a)), p=float(min(1, 2 * min(np.mean(d <= 0), np.mean(d >= 0)) + 1 / (1 + len(d))))))
    for j in range(M.m):
        add(L[j]["name"], L[j]["b"], th[j])
    for v, J in M.pairs():
        for x, y in zip(J[:-1], J[1:]):
            add(f"{M.names[x]} minus {M.names[y]}", L[x]["b"] - L[y]["b"], th[x] - th[y])
    return R


# ================================================================ general to specific, term by term
def prune(M, alpha=.05):
    """Drops one short-run term at a time, the one with the largest p-value, until all are significant."""
    cand, drop, path = list(M.ldy) + [i for q in M.ldw for i in q], [], []
    m = M
    while True:
        p = {i: m.ls.p[i] for i in cand if i not in drop}
        w = max(p, key=lambda i: p[i], default=None)
        if w is None or not p[w] > alpha:
            break
        path.append((m.ls.names[w], float(p[w]), m.ls.ic()))
        drop.append(w)
        m = M.like(rest={**M.rest, "drop": tuple(drop)})
    return m, path


def combos(M):
    """The four combinations of long-run and short-run symmetry (additive and lag by lag)."""
    R = []
    for lr, t1 in ((False, "Free long run"), (True, "Same long run")):
        for sr, t2 in ((None, "free short run"), ("add", "same short-run sum"), ("pair", "same short-run coefficients")):
            try:
                m = M.like(rest={"lr": lr, "sr": sr})
            except (ModelError, np.linalg.LinAlgError):
                continue
            R.append((f"{t1}, {t2}", m))
    return R


# ================================================================ thresholds
@njit(parallel=True, cache=True)
def _profile(D, Yc, X0, G, base):
    """SSR of every sample for every extra block. D: dependent (R, n); Yc: columns with lags of y (R, n, c); X0: fixed columns (n, k);
    G: extra blocks (g, n, c). base: SSR without a block."""
    R, n, c = Yc.shape
    k, ng, cg = X0.shape[1], G.shape[0], G.shape[2]
    out, b0 = np.full((R, ng), np.nan), np.full(R, np.nan)
    XX = X0.T @ X0
    XG = np.empty((ng, k, cg))
    GG = np.empty((ng, cg, cg))
    for g in range(ng):
        XG[g] = X0.T @ G[g]
        GG[g] = G[g].T @ G[g]
    K = k + c + cg + 1
    for r in prange(R):
        Q = np.empty((n, c + 1))
        for j in range(c):
            Q[:, j] = Yc[r, :, j]
        Q[:, c] = D[r]
        QQ, XQ = Q.T @ Q, X0.T @ Q
        S = np.zeros((K, K))
        S[:k, :k] = XX
        o = np.empty(K - 1, np.int64)
        for i in range(c):
            S[k + i, :k] = XQ[:, i]
            for j in range(c):
                S[k + i, k + j] = QQ[i, j]
        S[K - 1, :k] = XQ[:, c]
        S[K - 1, K - 1] = QQ[c, c]
        for j in range(c):
            S[K - 1, k + j] = QQ[c, j]
        L = np.zeros((K, K))
        for i in range(K - 1):
            o[i] = i
        b0[r] = A._ssr(S, o, k + c, L)
        for g in range(ng):
            GQ = G[g].T @ Q
            for i in range(cg):
                for j in range(k):
                    S[k + c + i, j] = XG[g, j, i]
                for j in range(c):
                    S[k + c + i, k + j] = GQ[i, j]
                for j in range(cg):
                    S[k + c + i, k + c + j] = GG[g, i, j]
                S[K - 1, k + c + i] = GQ[i, c]
            v = A._ssr(S, o, K - 1, L)
            if v > 0:
                out[r, g] = v
    return out, b0


def _pieces(M, Y):
    """Changes and lag columns of y for samples Y (R, T)."""
    n, t = M.T - M.start, np.arange(M.start, M.T)
    D = Y[:, t] - Y[:, t - 1]
    C = np.stack([Y[:, t - 1]] + [Y[:, t - l] - Y[:, t - l - 1] for l in range(1, M.p)], 2)
    return np.ascontiguousarray(D), np.ascontiguousarray(C)


def _block(M, w, q):
    """Level and current and lagged changes of one running sum, on the rows of the model."""
    t = np.arange(M.start, M.T)
    return np.column_stack([w[t - 1] if q else w[t]] + [w[t - l] - w[t - l - 1] for l in range(M.l0, q)])


def gridof(x, trim=.15, ng=100):
    d = np.sort(np.diff(x))
    n = len(d)
    g = np.unique(d[int(np.ceil(trim * n)) - 1:int(np.floor((1 - trim) * n))])
    return g if len(g) <= ng else np.unique(g[np.round(np.arange(ng) * (len(g) - 1) / (ng - 1)).astype(int)])


def _linmodel(M, src, cuts):
    """The model with the variable src split at the thresholds in cuts (none: not split). The lags stay."""
    regs, q = [], []
    for j, r in enumerate(M.regs):
        if r["src"] != src:
            regs.append(r)
            q.append(M.q[j])
    J = [j for j in range(M.m) if M.src[j] == src]
    v = M.regs[J[0]]["var"]
    B = A.bands(None, "cuts", cuts) if len(cuts) else A.bands(None, "lin")
    for i, (a, b) in enumerate(B):
        regs.append(dict(name=v if len(B) == 1 else f"{v}[{len(B) - i}]", var=v, src=src, lo=a, hi=b, group=M.regs[J[0]]["group"]))
        q.append(max(M.q[j] for j in J))
    return M.like(regs=regs, q=q, rest=None, vce="ols"), int(max(M.q[j] for j in J))


def threshold(M, src, trim=.15, ng=100, reps=299, seed=1, how="iid", blk=0, level=.95):
    """Least-squares estimate of the point that separates the changes of one variable in the whole error correction form; Hansen (2000)
    confidence set; sup F test of a model without a split, by a bootstrap that repeats the search."""
    m0, q = _linmodel(M, src, [])
    x = M.X[:, src]
    g, dx = gridof(x, trim, ng), np.diff(x)
    S = lambda c: np.r_[0, np.cumsum(np.where(dx <= c, dx, 0))]
    G = np.stack([_block(m0, S(c), q) for c in g])
    scal = np.maximum(np.sqrt((G ** 2).sum(1, keepdims=True)), 1e-300)
    X0 = m0.Z[:, [i for i in range(m0.ls.k) if i != 0 and i not in m0.ldy]]
    X0 = np.ascontiguousarray(X0 / np.maximum(np.sqrt((X0 ** 2).sum(0)), 1e-300))
    f = lambda Y: _profile(*_pieces(m0, Y), X0, np.ascontiguousarray(G / scal), 0)
    R, b0 = f(M.y[None])
    s, s0 = R[0], float(b0[0])
    i = int(np.nanargmin(s))
    smin, crit = float(s[i]), float(-2 * np.log(1 - np.sqrt(level)))
    LR = m0.n * (s - smin) / smin
    ok = np.flatnonzero(LR <= crit)

    def at(c):
        return float(m0.n * (f1(c) - smin) / smin)

    def f1(c):
        b = _block(m0, S(c), q)
        return float(_profile(*_pieces(m0, M.y[None]), X0, np.ascontiguousarray((b / np.maximum(np.sqrt((b ** 2).sum(0)), 1e-300))[None]), 0)[0][0, 0])
    obs, out = m0.n * (s0 - smin) / smin, {}
    if reps:
        b, e = _resid(m0, None)
        IX, Sg = A.draws(m0.n, reps, how, blk, np.random.default_rng(seed))
        Y = _ysim(m0.y, m0.W, m0.F, m0.case, m0.p, m0.q, m0.start, m0.l0, b, e, IX, Sg)
        Rb, bb = f(Y)
        mn = np.nanmin(Rb, 1)
        d = m0.n * (bb - mn) / mn
        d = d[np.isfinite(d)]
        out = dict(draws=d, p=float((1 + (d >= obs).sum()) / (1 + len(d))), cv=np.quantile(d, [.9, .95, .99]))
    lo = dx <= g[i]
    return dict(var=m0.regs[-1]["var"], g=g, LR=LR, est=float(g[i]), ci=(float(g[ok[0]]), float(g[ok[-1]])), holes=bool(len(ok) and len(ok) < ok[-1] - ok[0] + 1), crit=crit, zero=at(0.) if dx.min() < 0 < dx.max() else np.nan, mean=at(dx.mean()), mu=float(dx.mean()), sup=float(obs), above=float((~lo).mean()), n=len(dx), sd=float(dx.std(ddof=1)), **out)


# ================================================================ moving windows
def rolling(M, w=0, step=1):
    """The model with its lags in moving windows: long-run coefficients, adjustment, p-value of long-run symmetry for each split variable."""
    w = w or max(int(.4 * M.T), M.res.k + 12)
    if w >= M.T or w - M.start < M.res.k + 5:
        raise ModelError(f"The window must have between {M.start + M.res.k + 5} and {M.T - 1} periods.")
    O = []
    for e in range(w, M.T + 1, step):
        s = slice(e - w, e)
        try:
            m = M.like(y=M.y[s], X=M.X[s], F=M.F[s])
        except (ModelError, np.linalg.LinAlgError):
            continue
        L = m.longrun()[:M.m]
        O.append(dict(end=e - 1, b=[r["b"] for r in L], se=[r["se"] for r in L], phi=m.ls.b[0], sphi=m.ls.se[0], t=m.ls.t[0], p=[m.ls.wald(m.ls.pick([1 + a]) - m.ls.pick([1 + b]))["p"] for _, J in M.pairs() for a, b in [(J[0], J[-1])]]))
    if len(O) < 3:
        raise ModelError("Fewer than three windows could be estimated.")
    return O, w


# ================================================================ signed innovations
def _ar(x, m, first):
    W = np.column_stack([np.ones(len(x) - first)] + [x[first - j:len(x) - j] for j in range(1, m + 1)])
    v = x[first:]
    a = np.linalg.lstsq(W, v, rcond=None)[0]
    e = v - W @ a
    eta = np.zeros(len(x))
    eta[first:] = e
    return a, eta, float(e @ e)


def arorder(x, mx=6):
    n = len(x) - mx
    return min(range(1, mx + 1), key=lambda m: n * np.log(_ar(x, m, mx)[2] / n) + np.log(n) * (m + 1))


def _split(eta, x, tau):
    v = eta if tau is None else x - tau
    return v * (v > 0), v * (v <= 0)


def _idesign(dy, a, b, dZ, y, Z, p, q, r, first, hyb):
    lag = lambda v, j: v[first - j:len(v) - j]
    C = [np.ones(len(dy) - first)] + [lag(dy, j) for j in range(1, p + 1)] + [lag(a, j) for j in range(q + 1)] + [lag(b, j) for j in range(q + 1)]
    C += [lag(dZ[:, c], j) for j in range(r + 1) for c in range(dZ.shape[1])]
    if hyb:
        C += [lag(y, 1)] + [lag(Z[:, c], 1) for c in range(Z.shape[1])]
    return np.column_stack(C)


def _iresp(b, p, q, nz, r, hyb, H, sig):
    """Cumulative responses to a positive and to a negative innovation, and their difference. b: (K, draws)."""
    D = b.shape[1]
    ia, ib = 1 + p, 2 + p + q
    rho = b[ib + q + 1 + nz * (r + 1)] if hyb else np.zeros(D)
    out = []
    for o in (ia, ib):
        psi, c = np.zeros((H + 1, D)), np.zeros((H + 1, D))
        for h in range(H + 1):
            v = b[o + h].copy() if h <= q else np.zeros(D)
            for j in range(1, min(p, h) + 1):
                v += b[j] * psi[h - j]
            if h:
                v += rho * c[h - 1]
            psi[h] = v
            c[h] = v + (c[h - 1] if h else 0)
        out.append(sig * c)
    return np.stack(out + [out[0] - out[1]])


def _dwm(n, L, rng, reps):
    e = rng.standard_normal((reps, n + L - 1))
    c = np.cumsum(np.concatenate([np.zeros((reps, 1)), e], 1), 1)
    return (c[:, L:] - c[:, :-L]) / np.sqrt(L)


def innov(y, x, Z=None, P=12, Q=12, r=1, ar=0, mx=6, ic="aic", H=24, reps=499, dep=False, hyb=False, tau=None, level=.95, seed=1, lags=None):
    """Golitsis and Szamosi (2026): changes of y on current and lagged positive and negative innovations of x, with the cumulative responses.
    tau: split by the level of x instead of the sign of the innovation. hyb: adds the lagged levels. Wild bootstrap of both equations."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    N = len(y)
    Z = np.zeros((N, 0)) if Z is None else np.asarray(Z, float)
    nz = Z.shape[1]
    dy, dZ = np.r_[0, np.diff(y)], np.diff(Z, axis=0, prepend=Z[:1]) if nz else np.zeros((N, 0))
    m = int(ar) or arorder(x, min(mx, N // 10))
    a, eta, s = _ar(x, m, m)
    sig = np.sqrt(s / (N - 2 * m - 1)) if tau is None else 1.
    A1, B1 = _split(eta, x, tau)
    r = r if nz else 0
    fst = lambda p, q: max(p + 1, m + q, r + 1, 1)
    top = []
    if lags is None:
        f0 = fst(P, Q)
        n = N - f0
        if n < 2 * Q + P + 15:
            raise ModelError("Too few periods for these lags of the innovations. Reduce the largest orders.")
        for p in range(P + 1):
            for q in range(Q + 1):
                W = _idesign(dy, A1, B1, dZ, y, Z, p, q, r, f0, hyb)
                e = dy[f0:] - W @ np.linalg.lstsq(W, dy[f0:], rcond=None)[0]
                top.append((n * np.log(e @ e / n) + (2 if ic == "aic" else np.log(n)) * W.shape[1], p, q))
        top.sort()
        p, q = top[0][1:]
    else:
        p, q = lags
    f0 = fst(p, q)
    W = _idesign(dy, A1, B1, dZ, y, Z, p, q, r, f0, hyb)
    nm = ["Constant"] + [f"Δy(-{j})" for j in range(1, p + 1)] + [f"{s_}(-{j})" if j else s_ for s_ in ("Positive innovation", "Negative innovation") for j in range(q + 1)] + [f"Δz{c + 1}" + (f"(-{j})" if j else "") for j in range(r + 1) for c in range(nz)] * (nz > 0) + (["y(-1)"] + [f"z{c + 1}(-1)" for c in range(nz)] if hyb else [])
    g = LS(dy[f0:], W, nm, "hac", _ceil(len(W)))
    R = lambda b, s_=sig: _iresp(b, p, q, nz, r, hyb, H, s_)
    est = R(g.b[:, None])[:, :, 0]
    J = np.stack([(R((g.b + d)[:, None]) - R((g.b - d)[:, None]))[:, :, 0] / (2 * d.max()) for d in np.diag(1e-5 * np.maximum(np.abs(g.b), 1e-3))], 2)
    se = np.sqrt(np.maximum(np.einsum("abi,ij,abj->ab", J, g.V, J), 0))
    out = dict(est=est, se=se, reg=g, p=p, q=q, ar=m, a=a, sig=float(sig), top=top[:20], n=g.n, H=H, hyb=hyb, tau=tau, npos=int((A1 != 0).sum()), nneg=int((B1 != 0).sum()))
    d = np.zeros((2, g.k))
    d[0, 1 + p:2 + p + q], d[0, 2 + p + q:3 + p + 2 * q] = 1, -1
    out["sum"] = g.wald(d[0])
    out["all"] = g.wald(np.array([np.eye(g.k)[1 + p + j] - np.eye(g.k)[2 + p + q + j] for j in range(q + 1)]))
    z = 1 - g.b[1:1 + p].sum()
    out["pulse"] = (float(g.b[1 + p:2 + p + q].sum() / z), float(g.b[2 + p + q:3 + p + 2 * q].sum() / z))
    if reps:
        rng = np.random.default_rng(seed)
        L = _ceil(g.n)
        w = _dwm(N, max(L, 1), rng, reps) if dep else rng.choice([-1., 1.], (reps, N))
        u = np.zeros(N)
        u[f0:] = g.e
        ko = 1 + p
        lag = lambda v, j: v[f0 - j:N - j]
        D = np.full((reps, 3, H + 1), np.nan)
        zc = W[:, 3 + p + 2 * q:3 + p + 2 * q + nz * (r + 1)] @ g.b[3 + p + 2 * q:3 + p + 2 * q + nz * (r + 1)] if nz else 0.
        if hyb and nz:
            zc = zc + W[:, -nz:] @ g.b[-nz:]
        rh = g.b[3 + p + 2 * q + nz * (r + 1)] if hyb else 0.
        for i in range(reps):
            ee = eta * w[i]
            xs = x.copy()
            for t in range(m, N):
                xs[t] = a[0] + ee[t] + a[1:] @ xs[t - m:t][::-1]
            As, Bs = _split(ee, xs, tau)
            z0 = g.b[0] + zc + sum(g.b[ko + j] * lag(As, j) + g.b[ko + q + 1 + j] * lag(Bs, j) for j in range(q + 1)) + (u * w[i])[f0:]
            ds, ys = dy.copy(), y.copy()
            for t in range(f0, N):
                v = z0[t - f0] + rh * ys[t - 1]
                for j in range(1, p + 1):
                    v += g.b[j] * ds[t - j]
                ds[t] = v
                ys[t] = ys[t - 1] + v
            s1 = sig
            if tau is None:
                _, e1, q1 = _ar(xs, m, m)
                As, Bs = _split(e1, xs, None)
                s1 = np.sqrt(q1 / (N - 2 * m - 1))
            W1 = _idesign(ds, As, Bs, dZ, ys, Z, p, q, r, f0, hyb)
            D[i] = R(np.linalg.lstsq(W1, ds[f0:], rcond=None)[0][:, None], s1)[:, :, 0]
        out["lo"], out["hi"] = np.quantile(D, .5 - level / 2, axis=0), np.quantile(D, .5 + level / 2, axis=0)
        out["draws"] = D
    return out


def lp(y, x, Z=None, ar=0, mx=6, lags=2, H=24):
    """Local projections of y(t+h) - y(t-1) on the positive and negative innovations of x, Newey-West errors."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    N = len(y)
    Z = np.zeros((N, 0)) if Z is None else np.asarray(Z, float)
    dy, dZ = np.r_[0, np.diff(y)], np.diff(Z, axis=0, prepend=Z[:1]) if Z.shape[1] else np.zeros((N, 0))
    m = int(ar) or arorder(x, min(mx, N // 10))
    a, eta, s = _ar(x, m, m)
    sig = np.sqrt(s / (N - 2 * m - 1))
    A1, B1 = _split(eta, x, None)
    f0 = max(lags + 1, m + lags)
    M, S, pv = np.full((3, H + 1), np.nan), np.full((3, H + 1), np.nan), np.full(H + 1, np.nan)
    for h in range(H + 1):
        t = np.arange(f0, N - h)
        W = np.column_stack([A1[t], B1[t], np.ones(len(t))] + [v[t - j] for j in range(1, lags + 1) for v in (dy, A1, B1)] + [dZ[t - j, c] for j in range(1, lags + 1) for c in range(Z.shape[1])])
        if len(t) <= W.shape[1] + 5:
            break
        g = LS(y[t + h] - y[t - 1], W, None, "hac", max(_ceil(len(t)), h + 1))
        d = np.zeros(g.k)
        d[:2] = 1, -1
        M[:, h] = sig * np.array([g.b[0], g.b[1], g.b[0] - g.b[1]])
        S[:, h] = sig * np.array([g.se[0], g.se[1], np.sqrt(d @ g.V @ d)])
        pv[h] = g.wald(d)["p"]
    return dict(est=M, se=S, p=pv, ar=m, sig=float(sig), n=N - f0, lags=lags, H=H)


# ================================================================ protocol
def _adf(x, L, det, first):
    dx = np.r_[0, np.diff(x)]
    t = np.arange(first, len(x))
    W = np.column_stack([x[t - 1]] + [dx[t - j] for j in range(1, L + 1)] + [np.ones(len(t))] * (det >= 1) + [t + 1.] * (det >= 2))
    s = np.maximum(np.abs(W).max(0), 1e-300)
    P = np.linalg.inv((W / s).T @ (W / s)) / np.outer(s, s)
    b = P @ (W.T @ dx[t])
    e = dx[t] - W @ b
    v = e @ e / (len(t) - W.shape[1])
    return b[0] / np.sqrt(v * P[0, 0]), 1 + b[0], np.sqrt(v * P[0, 0]), float(e @ e), W.shape[1]


def _adfsel(x, mx, det):
    n = len(x) - mx - 1
    f = lambda L: (lambda r: n * np.log(r[3] / n) + np.log(n) * r[4])(_adf(x, L, det, mx + 1))
    return min(range(mx + 1), key=f)


def gridci(x, L, level=.95, reps=199, ng=25, seed=1):
    """Hansen (1999) grid bootstrap interval for the sum of the autoregressive coefficients."""
    rng, f0 = np.random.default_rng(seed), L + 1
    _, a, se, *_ = _adf(x, L, 1, f0)
    dx, t = np.r_[0, np.diff(x)], np.arange(f0, len(x))
    g = a + (-3 + 8 * np.arange(ng) / (ng - 1)) * se
    lo, hi = np.empty(ng), np.empty(ng)
    W = np.column_stack([np.ones(len(t))] + [dx[t - j] for j in range(1, L + 1)])
    for i, c in enumerate(g):
        v = x[t] - c * x[t - 1]
        b = np.linalg.lstsq(W, v, rcond=None)[0]
        u = v - W @ b
        X = np.tile(x[:, None], (1, reps))
        D = np.tile(dx[:, None], (1, reps))
        E = u[rng.integers(0, len(u), (len(t), reps))]
        for k, s in enumerate(t):
            w = b[0] + c * X[s - 1] + E[k]
            for j in range(1, L + 1):
                w = w + b[j] * D[s - j]
            X[s], D[s] = w, w - X[s - 1]
        z = np.array([(r[1] - c) / r[2] for r in (_adf(X[:, k], L, 1, f0) for k in range(reps))])
        lo[i], hi[i] = np.quantile(z, [.5 - level / 2, .5 + level / 2])
    ts = (a - g) / se

    def cross(d):
        k = np.flatnonzero(np.sign(d[:-1]) != np.sign(d[1:]))
        return float(g[k[0]] - d[k[0]] * (g[k[0] + 1] - g[k[0]]) / (d[k[0] + 1] - d[k[0]])) if len(k) else float(g[0] if np.abs(d[0]) < np.abs(d[-1]) else g[-1])
    return float(a), cross(ts - hi), cross(ts - lo)


def protocol(M, reps=499, grid=199, seed=1, mx=8):
    """Golitsis and Szamosi (2026), section 2.6: is the asymmetry only a drift?"""
    from . import post
    mx, B = min(mx, M.T // 10), []
    for v, J in M.pairs():
        if len(J) != 2:
            continue
        x, a, b = M.X[:, M.src[J[0]]], M.W[:, J[0]], M.W[:, J[1]]
        c = np.corrcoef(a, -b)[0, 1]
        W = np.column_stack([b, np.ones(M.T)])
        u = a - W @ np.linalg.lstsq(W, a, rcond=None)[0]
        L, k = _adfsel(u, mx, 0), _adfsel(x, mx, 1)
        s = _adf(x, k, 1, k + 1)
        g = gridci(x, k, reps=grid, seed=seed) if grid else (s[1], np.nan, np.nan)
        B.append(dict(var=v, corr=float(c), vif=float(1 / max(1 - c * c, 1e-12)), eg=float(_adf(u, L, 0, L + 1)[0]), adf=float(s[0]), ar=float(s[1]), lo=g[1], hi=g[2]))
    C = []
    for case in (3, 5):
        try:
            m = M.like(case=case, rest=None, vce="hac")
        except (ModelError, np.linalg.LinAlgError):
            continue
        S = [r for r in symboot(m, reps, seed, "gs")["rows"] if r["key"] == "lr"]
        for r, d in zip([r for r in S if r["Variable"] != "All split variables"], post.drift(m)):
            C.append(dict(case=case, var=d["name"], est=d["est"], bench=d["bench"], ratio=d["ratio"], W=r["W"], p=r["pchi"], pb=r["pb"]))
    return dict(branch=B, cases=C)


def regimes(M):
    """Number, share, mean and sum of the changes in each part of the split variables."""
    R = []
    for v, J in M.pairs():
        dx = np.diff(M.X[:, M.src[J[0]]])
        for j in J:
            k = (dx > M.lo[j]) & (dx <= M.hi[j])
            z = dx[k]
            R.append(dict(var=v, part=M.names[j], lo=float(M.lo[j]), hi=float(M.hi[j]), n=int(k.sum()), share=float(k.mean()), mean=float(z.mean()) if len(z) else np.nan, sd=float(z.std(ddof=1)) if len(z) > 1 else np.nan, min=float(z.min()) if len(z) else np.nan, max=float(z.max()) if len(z) else np.nan, sum=float(z.sum()), used=int((k & (np.arange(1, M.T) >= M.start)).sum())))
    return R


# ================================================================ two steps in the coefficients of the model
def twocoef(M, T2):
    """Coefficients of the error correction form implied by the two-step estimates, for multipliers."""
    b = np.zeros(M.ls.k)
    s, nm = T2["sr"], {n: i for i, n in enumerate(T2["sr"].names)}
    L = {r["name"]: r["b"] for r in T2["lr"]}
    b[0] = s.b[0]
    for j, n in enumerate(M.names):
        b[1 + j] = -s.b[0] * L[n]
    for i, n in enumerate(M.ls.names):
        if n in nm and n not in ("Constant", "Trend"):
            b[i] = s.b[nm[n]]
    return b
