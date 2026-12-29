"""Smooth transition regression; thresholds that move over time; segmented regression; breaks in quantile regressions."""
import math
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from scipy import optimize, stats
from .base import ModelError
from .lsq import LS, rss
from .nbx import jit, ca
from .tar import _cum, _part, _scan, _fin

FORM = {"lstr1": "Logistic, one threshold", "lstr2": "Logistic, two thresholds", "estr": "Exponential"}


def G(form, g, c, s, sc):
    if form == "lstr1":
        return 1 / (1 + np.exp(-np.clip(g * (s - c[0]) / sc, -500, 500)))
    if form == "lstr2":
        return 1 / (1 + np.exp(-np.clip(g * (s - c[0]) * (s - c[1]) / sc ** 2, -500, 500)))
    return 1 - np.exp(-np.clip(g * (s - c[0]) ** 2 / sc ** 2, 0, 500))


def _F(s0, s1, q, d, dist="F"):
    F = (s0 - s1) / q / (s1 / d)
    return float(F), q, d, float(stats.f.sf(F, q, d))


def linearity(y, X, s, robust=False):
    """Luukkonen, Saikkonen and Terasvirta (1988), Terasvirta (1994), Escribano and Jorda (1999). X without the constant's products when s is a regressor."""
    n = len(y)
    s = (s - s.mean()) / s.std()
    inx = np.linalg.matrix_rank(np.column_stack([X, s])) == np.linalg.matrix_rank(X)
    v = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0]
    P = X[:, v] if inx else X
    if not len(v) and inx:
        raise ModelError("The test needs a regressor other than the constant.")
    D = [P * (s ** k)[:, None] for k in (1, 2, 3, 4)]
    r = [rss(y, np.column_stack([X] + D[:k])) for k in range(5)]
    S, R = [a[0] for a in r], [a[1] for a in r]
    k0, m = X.shape[1], P.shape[1]
    if n < k0 + 4 * m + 5:
        raise ModelError("Too few periods for the test with so many regressors.")
    f = lambda a, b: _F(S[a], S[b], (b - a) * m, n - k0 - b * m)
    e0 = r[0][1]

    def fr(a, b):                                            # robust LM of Granger and Terasvirta (1993)
        Z0, Z1 = np.column_stack([X] + D[:a]), np.column_stack(D[a:b])
        e = rss(y, Z0)[1]
        U = (Z1 - Z0 @ np.linalg.lstsq(Z0, Z1, rcond=None)[0]) * e[:, None]
        q = np.linalg.matrix_rank(U)
        o = np.ones(n)
        v = n - rss(o, U)[0]
        return _F(n, n - v, q, n - k0 - b * m)
    g = fr if robust else f
    out = {"LM3": g(0, 3), "LM1": g(0, 1), "LM2": g(0, 2), "H04": g(2, 3), "H03": g(1, 2), "H02": g(0, 1), "LM4": g(0, 4)}
    # Escribano and Jorda: odd against even powers
    z = lambda ix: rss(y, np.column_stack([X] + [D[i] for i in ix]))[0]
    d = n - k0 - 4 * m
    out["H0E"] = _F(z([0, 2]), S[4], 2 * m, d)
    out["H0L"] = _F(z([1, 3]), S[4], 2 * m, d)
    p = {k: out[k][3] for k in ("H04", "H03", "H02")}
    out["rule"] = "estr" if p["H03"] < min(p["H04"], p["H02"]) else "lstr1"
    out["ej"] = "lstr1" if out["H0L"][3] < out["H0E"][3] else "estr"
    return out


def fit(y, X, s, form="lstr1", W=None, trim=.1, gmax=100., robust=True, start=None):
    """y = X b + G(s) X d + W a. Grid over the speed and the location, then least squares over all parameters."""
    n, k = X.shape
    W = np.zeros((n, 0)) if W is None else W
    sc = s.std()
    qs = np.quantile(s, np.linspace(trim, 1 - trim, 31))
    gs = np.exp(np.linspace(math.log(.3), math.log(min(gmax, 60)), 22))
    cs = [(c,) for c in qs] if form != "lstr2" else [(a, b) for i, a in enumerate(qs[::3]) for b in qs[::3][i:]]

    def ssr(g, c):
        w = G(form, g, c, s, sc)
        Z = np.column_stack([X, X * w[:, None], W])
        b = np.linalg.lstsq(Z, y, rcond=1e-11)[0]
        e = y - Z @ b
        return e @ e, b, e, w, Z
    tab = np.array([[ssr(g, c)[0] for c in cs] for g in gs])
    i, j = np.unravel_index(np.argmin(tab), tab.shape)
    lo, hi = np.quantile(s, [trim / 2, 1 - trim / 2])
    best = None
    od = np.argsort(tab.ravel())[:40]
    st, seen = [], []
    for v in od:                                             # a few different starting points
        a = np.unravel_index(v, tab.shape)
        if all(abs(a[0] - q[0]) + abs(a[1] - q[1]) > 4 for q in seen):
            seen.append(a)
            st.append(np.r_[math.log(gs[a[0]]), cs[a[1]]])
        if len(st) == 3:
            break
    for x0 in st:
        r = optimize.minimize(lambda u: ssr(math.exp(u[0]), np.sort(u[1:]))[0] / tab.min(), x0, method="L-BFGS-B", bounds=[(math.log(.05), math.log(gmax))] + [(lo, hi)] * (len(x0) - 1))
        r = optimize.minimize(lambda u: ssr(math.exp(min(max(u[0], math.log(.05)), math.log(gmax))), np.sort(np.clip(u[1:], lo, hi)))[0] / tab.min(), r.x, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-11, maxiter=2000))
        if best is None or r.fun < best.fun - 1e-10:
            best = r
    g = math.exp(min(max(best.x[0], math.log(.05)), math.log(gmax)))
    c = np.sort(np.clip(best.x[1:], lo, hi))
    v, b, e, w, Z = ssr(g, c)
    d = X @ b[k:2 * k]
    # derivatives of the fitted values
    h = lambda f, x, dx: (f(x + dx) - f(x - dx)) / (2 * dx)
    J = [Z, d * h(lambda a: G(form, a, c, s, sc), g, 1e-5 * g)]
    for q in range(len(c)):
        def f(a, q=q):
            z = c.copy()
            z[q] = a
            return G(form, g, z, s, sc)
        J.append(d * h(f, c[q], 1e-5 * sc))
    J = np.column_stack(J)
    m = J.shape[1]
    sca = np.sqrt((J ** 2).sum(0))
    sca[sca == 0] = 1
    A = np.linalg.pinv((J / sca).T @ (J / sca), rcond=1e-13)
    A = A / np.outer(sca, sca)
    s2 = v / (n - m)
    V = A @ ((J * (e ** 2)[:, None]).T @ J) @ A * n / (n - m) if robust else A * s2
    th = np.r_[b, g, c]
    return dict(form=form, g=g, c=c, b=b, th=th, se=np.sqrt(np.maximum(np.diag(V), 0)), V=V, e=e, w=w, J=J, ssr=v, s2=s2, n=n, m=m, k=k, sc=sc, r2=1 - v / np.sum((y - y.mean()) ** 2), fit=y - e, gs=gs, cs=[a[0] for a in cs], tab=tab, bound=g > .98 * gmax,
                aic=n * math.log(v / n) + 2 * m, bic=n * math.log(v / n) + m * math.log(n))


def after(r, y, X, s, W, lags=(1, 2, 4), others=None):
    """Tests of the estimated model (Eitrheim and Terasvirta 1996): errors, remaining nonlinearity, constancy of the coefficients, changing variance."""
    n, J, e = r["n"], r["J"] / np.maximum(np.sqrt((r["J"] ** 2).sum(0)), 1e-300), r["e"]
    e = e - J @ np.linalg.lstsq(J, e, rcond=1e-11)[0]
    s0, m = e @ e, r["m"]
    out = []

    def add(nm, A, null):
        q = np.linalg.matrix_rank(np.column_stack([J, A])) - np.linalg.matrix_rank(J)
        s1 = rss(e, np.column_stack([J, A]))[0]
        d = n - m - q
        if d > 3 and q:
            out.append((nm, *_F(s0, s1, q, d), null))
    for L in lags:
        add(f"Serial correlation, lags 1 to {L}", np.column_stack([np.r_[np.zeros(j), e[:-j]] for j in range(1, L + 1)]), "the errors are not correlated")
    z = [j for j in range(X.shape[1]) if np.ptp(X[:, j]) > 0]
    u = (s - s.mean()) / s.std()
    add("Remaining nonlinearity, same transition variable", np.column_stack([X[:, z] * (u ** k)[:, None] for k in (1, 2, 3)]), "one transition is enough")
    t = np.arange(1, n + 1) / n
    for k, a in ((1, "steady change"), (3, "change of any shape")):
        A = np.column_stack([np.column_stack([X, X * r["w"][:, None]]) * (t ** i)[:, None] for i in range(1, k + 1)])
        add(f"Constant coefficients against {a} over time", A, "the coefficients do not change over time")
    for q in (1, 4):
        a = r["e"] ** 2
        Z = np.column_stack([np.ones(n - q)] + [a[q - j:n - j] for j in range(1, q + 1)])
        v = rss(a[q:], Z)[0]
        T = (n - q) * (1 - v / np.sum((a[q:] - a[q:].mean()) ** 2))
        out.append((f"ARCH effects, lags 1 to {q}" if q > 1 else "ARCH effects, lag 1", float(T), q, 0, float(stats.chi2.sf(T, q)), "the variance of the errors does not depend on its past"))
    jb = stats.jarque_bera(r["e"])
    out.append(("Jarque-Bera, normal errors", float(jb[0]), 2, 0, float(jb[1]), "the errors are normal"))
    return out


# ================================================================ thresholds that move
def constancy(y, X, q, T, direction=0, trim=.1, B=20000):
    """Lee and Wang (2023): is the threshold the same for all periods? Built only on the model with a constant threshold."""
    n, k = X.shape
    c = T.search(1)[0]
    g = T.value(c)[0]
    Z = np.column_stack([X, X * (q <= g)[:, None]])
    e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    o = np.argsort(q, kind="stable")
    A, u = X[o], e[o]
    b = math.sqrt(1 / 12) * n ** -.2
    lo, hi = int(n * trim), int(n * (1 - trim))
    i = np.arange(lo, hi)
    K = np.exp(-.5 * ((np.arange(n)[None] - i[:, None]) / (n * b)) ** 2) / math.sqrt(2 * math.pi) / (n * b)
    AA = A[:, :, None] * A[:, None, :]
    D = np.einsum("in,njk->ijk", K, AA)
    V = np.einsum("in,njk->ijk", K, AA * (u ** 2)[:, None, None])
    v = np.zeros(k)
    v[direction] = 1
    d = np.linalg.solve(D, np.broadcast_to(v[None, :, None], (len(i), k, 1)))[:, :, 0]
    a = np.einsum("ij,ijk,ik->i", d, V, d)
    h = np.cumsum(1 / a) / n
    gg = h / h[-1]
    S = np.cumsum(np.einsum("ij,ij->i", d, A[i]) / np.sqrt(a) * u[i]) / math.sqrt(n)
    p = int(np.sum(q <= g)) - 1 - lo
    if p < 1 or p >= len(i) - 1:
        raise ModelError("The estimated threshold lies at the edge of the sample, so its constancy cannot be tested.")
    r0, S0, S1 = gg[p], S[p], S[-1]
    t = np.arange(1, n + 1) / n
    j = np.searchsorted(gg, t, side="right") - 1
    s = np.where(j >= 0, S[np.maximum(j, 0)], 0)
    m = int(r0 * n)
    z = np.empty(n)
    z[:m] = (s[:m] - t[:m] / r0 * S0) / math.sqrt(r0)
    z[m:] = ((S1 - s[m:]) - (1 - t[m:]) / (1 - r0) * (S1 - S0)) / math.sqrt(1 - r0)
    ct = float(np.mean(z[:m] ** 2) + np.mean(z[m:] ** 2))
    x = np.random.default_rng(1).exponential(2., (B, 60)) @ (1 / (np.pi * np.arange(1, 61)) ** 2)      # squares of a two-dimensional bridge
    return ct, float((np.sum(x >= ct) + 1) / (B + 1)), [float(v) for v in np.quantile(x, [.9, .95, .99])], z ** 2


def _basis(kind, n, kmax=3, C=None):
    t = np.arange(1, n + 1) / n
    if kind == "fourier":
        return [(f"k = {k}", np.column_stack([np.sin(2 * np.pi * k * t), np.cos(2 * np.pi * k * t)])) for k in range(1, kmax + 1)]
    if kind == "trend":
        return [("", (t - t.mean())[:, None])]
    if kind == "shift":
        lo, hi = int(.15 * n), int(.85 * n)
        return [(j, (np.arange(n) >= j)[:, None] * 1.) for j in np.unique(np.linspace(lo, hi, 40).round().astype(int))]
    return [("", (C - C.mean(0)) / C.std(0))]


@jit
def _move(R, kx, q, S, A, h, step):
    """Smallest sum of squares over the grid A of slopes and all levels of the threshold. R: rows [X, W, y]."""
    best, ia, ig = np.inf, -1, 0.
    n = len(q)
    for i in range(len(A)):
        z = q.copy()
        for j in range(S.shape[1]):
            for t in range(n):
                z[t] -= A[i, j] * S[t, j]
        o = np.argsort(z)
        C = _cum(R[o])
        cand = np.arange(h, n - h + 1, step)
        v = _scan(C, kx, np.array([1]), 0, cand, h)
        m = np.argmin(v)
        if v[m] < best:
            best, ia, ig = v[m], i, z[o[cand[m] - 1]]
    return best, ia, ig


def _search(R, kx, q, bases, h, grid, passes, sd):
    best = (np.inf,)
    n = len(q)
    step = max(1, (n - 2 * h) // 60)
    for nm, S in bases:
        m = S.shape[1]
        g = np.linspace(-1, 1, grid) * 2 * sd
        A = np.array(np.meshgrid(*[g] * m, indexing="ij")).reshape(m, -1).T
        w = g[1] - g[0]
        c = None
        for ps in range(passes + 1):
            s, i, lv = _move(R, kx, q, ca(S), ca(A), h, step if ps < passes else 1)
            if c is None or s < c[0]:
                c = (s, A[i].copy(), lv)
            w = w / 2.5
            a = np.linspace(-1.5, 1.5, 7) * w
            A = c[1] + np.array(np.meshgrid(*[a] * m, indexing="ij")).reshape(m, -1).T
        if c[0] < best[0]:
            best = (c[0], c[1], c[2], nm, S)
    return best


def moving(y, X, W, q, kind="fourier", kmax=2, C=None, trim=.15, B=99, grid=9, seed=1, cb=None):
    """Threshold g(t) = level + slopes x functions of time (Yang, Lee and Chen 2021) or of covariates. Tests by a wild bootstrap that repeats the search."""
    n, kx = X.shape
    h = max(int(math.ceil(trim * n)), kx + 2)
    R = ca(np.column_stack([X, W, y]))
    bases = _basis(kind, n, kmax, C)
    sd = float(np.std(q))
    one = grid if bases[0][1].shape[1] <= 2 else 5
    full = _search(R, kx, q, bases, h, 2 * one - 1 if bases[0][1].shape[1] == 1 else one, 2, sd)
    o = np.argsort(q, kind="stable")
    cand = np.arange(h, n - h + 1)
    qs = q[o]
    cand = cand[qs[np.minimum(cand, n - 1)] - qs[cand - 1] > 1e-6 * (qs[-1] - qs[0])]

    def const(R):
        v = _scan(_cum(R[o]), kx, np.array([1]), 0, cand, h)
        i = int(np.argmin(v))
        return v[i], qs[cand[i] - 1]
    s1, g1 = const(R)
    Z0 = np.column_stack([X, W])
    s0, e0 = rss(y, Z0)
    lo = q <= g1
    Z1 = np.column_stack([X * lo[:, None], X * ~lo[:, None], W])
    e1 = rss(y, Z1)[1]
    s2, a, lv, nm, S = full
    if s2 > s1:                                              # the constant threshold is one of the candidates
        s2, a, lv = s1, a * 0, g1
    F = {"Linear against a constant threshold": n * (s0 - s1) / s1, "Linear against a moving threshold": n * (s0 - s2) / s2, "Constant against a moving threshold": n * (s1 - s2) / s2}
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((n, B))

    def one_(b):
        out = []
        for f, e in ((y - e0, e0), (y - e1, e1)):
            r = R.copy()
            r[:, -1] = f + e * U[:, b]
            c0 = rss(r[:, -1], Z0)[0]
            c1 = const(r)[0]
            c2 = min(_search(r, kx, q, bases, h, 5 if S.shape[1] > 1 else 9, 1, sd)[0], c1)
            out += [n * (c0 - c1) / c1, n * (c0 - c2) / c2, n * (c1 - c2) / c2]
        return out
    D = []
    with ThreadPoolExecutor(4) as ex:
        for i, d in enumerate(ex.map(one_, range(B))):
            D.append(d)
            if cb and i % 5 == 0:
                cb(i / B)
    D = np.array(D).reshape(B, 6)
    tst = [(k, float(v), float((np.sum(D[:, j] >= v) + 1) / (B + 1)), float(np.quantile(D[:, j], .95))) for (k, v), j in zip(F.items(), (0, 1, 5))] if B else [(k, float(v), np.nan, np.nan) for k, v in F.items()]
    path = lv + S @ a
    return dict(a=a, level=lv, name=nm, path=path, lo=q <= path, ssr=(s0, s1, s2), g1=g1, tests=tst, draws=D, kind=kind)


def recent(y, X, W, q, m=12, kind="quant", trim=.15, B=199, seed=1, z=None):
    """Threshold set by the recent past of the variable: a quantile of its last m values (Motegi, Dennis and Hamori 2022) or their moving average (kind = mean). z: series before the sample is included in q's history."""
    n, kx = X.shape
    h = max(int(math.ceil(trim * n)), kx + 2)
    H = np.lib.stride_tricks.sliding_window_view(z, m)[-n - 1:-1]
    if len(H) < n:
        raise ModelError("The window is too long for the sample.")
    if kind == "quant":
        P = np.sort(H, 1)
        cand = [(i + 1) / m for i in range(m)]
    else:
        P = H.mean(1)[:, None]
        cand = [np.nan]
    I = q[:, None] <= P
    ok = (I.sum(0) >= h) & ((~I).sum(0) >= h)
    if not ok.any():
        raise ModelError("No quantile leaves enough periods in both regimes. Use a smaller share or another window.")
    Z0 = np.column_stack([X, W])
    Q0 = np.linalg.qr(Z0)[0]
    ix = np.flatnonzero(ok)
    Qs = [np.linalg.qr(np.column_stack([X * I[:, [i]], X * ~I[:, [i]], W]))[0] for i in ix]
    f = lambda Y: np.array([(Y ** 2).sum(0) - ((q_.T @ Y) ** 2).sum(0) for q_ in Qs])
    s = f(y[:, None])[:, 0]
    j = int(np.argmin(s))
    e0 = y - Q0 @ (Q0.T @ y)
    F = n * (e0 @ e0 - s[j]) / s[j]
    Y = e0[:, None] * np.random.default_rng(seed).standard_normal((n, B))
    a = (Y ** 2).sum(0) - ((Q0.T @ Y) ** 2).sum(0)
    b = f(Y).min(0)
    D = n * (a - b) / b
    return dict(c=cand[ix[j]], path=P[:, ix[j]], lo=I[:, ix[j]], ssr=float(s[j]), F=float(F), p=float((np.sum(D >= F) + 1) / (B + 1)), prof=([cand[i] for i in ix], s), draws=D)


# ================================================================ segmented regression
def segmented(y, x, W, K=1, level=.95, robust=False, starts=None, maxit=60):
    """Muggeo (2003): continuous lines in x with K points of change; the other regressors in W."""
    n = len(y)
    v = np.unique(x)
    if len(v) < 2 * K + 4:
        raise ModelError("The variable has too few different values for these points.")
    lo, hi = np.quantile(x, [.05, .95])
    Z = np.column_stack([x, W])

    def ss(p):
        return rss(y, np.column_stack([Z] + [np.maximum(x - a, 0) for a in p]))[0]
    g = np.quantile(x, np.linspace(.05, .95, 61))
    g = np.unique(g)
    p = list(starts) if starts is not None else []
    while len(p) < K:                                        # add the best point, then move all
        s = [ss(p + [a]) if all(np.sum((x > min(a, b)) & (x <= max(a, b))) > 3 for b in p) else np.inf for a in g]
        p.append(float(g[int(np.argmin(s))]))
        for _ in range(4):
            q = list(p)
            for i in range(len(p)):
                o = p[:i] + p[i + 1:]
                s = [ss(o + [a]) if all(np.sum((x > min(a, b)) & (x <= max(a, b))) > 3 for b in o) else np.inf for a in g]
                p[i] = float(g[int(np.argmin(s))])
            if p == q:
                break
    p = np.sort(np.array(p))
    f = lambda u: ss(np.sort(np.clip(u, lo, hi))) / n
    r = optimize.minimize(f, p, method="Nelder-Mead", options=dict(xatol=1e-9 * np.ptp(x), fatol=1e-13, maxiter=4000, initial_simplex=np.vstack([p] + [p + np.eye(K)[i] * .02 * np.ptp(x) for i in range(K)])))
    p = np.sort(np.clip(r.x, lo, hi)) if r.fun <= f(p) else p
    U = np.column_stack([np.maximum(x - a, 0) for a in p])
    q = np.linalg.lstsq(np.column_stack([Z, U]), y, rcond=None)[0]
    k = Z.shape[1]
    J = np.column_stack([Z, U, (x[:, None] > p[None]) * -q[k:]])
    e = y - np.column_stack([Z, U]) @ q
    m = J.shape[1]
    d = np.sqrt((J ** 2).sum(0))
    d[d == 0] = 1
    A = np.linalg.pinv((J / d).T @ (J / d)) / np.outer(d, d)
    s2 = e @ e / (n - m)
    V = A @ ((J * (e ** 2)[:, None]).T @ J) @ A * n / (n - m) if robust else A * s2
    c = stats.t.ppf(.5 + level / 2, n - m)
    L = np.zeros((K + 1, m))
    L[:, 0] = 1
    for i in range(K):
        L[i + 1:, k + i] = 1
    sl, sse = L[:, :len(q)] @ q, np.sqrt(np.einsum("ij,jk,ik->i", L, V, L))
    ps = np.sqrt(np.diag(V))[k + K:]
    return dict(p=p, pse=ps, plo=p - c * ps, phi=p + c * ps, slope=sl, sse=sse, b=q, se=np.sqrt(np.diag(V))[:k + K], e=e, ssr=float(e @ e), n=n, m=m, df=n - m, U=U, bic=n * math.log(e @ e / n) + math.log(n) * (m + 1), aic=n * math.log(e @ e / n) + 2 * (m + 1), r2=1 - e @ e / np.sum((y - y.mean()) ** 2), V=V)


def davies(y, x, W, k=10, U=None):
    """Davies (1987, 2002): no change of slope, with an upper bound of the p-value; and the score test of Muggeo (2016)."""
    n = len(y)
    Z = np.column_stack([x, W] + ([U] if U is not None else []))
    from scipy.special import gammaln
    v = np.quantile(x, [.05, .95])
    g = np.linspace(v[0], v[1], k)
    t, d = [], n - Z.shape[1] - 1
    Q = np.linalg.qr(Z)[0]
    r = y - Q @ (Q.T @ y)
    for a in g:
        u = np.maximum(x - a, 0)
        u = u - Q @ (Q.T @ u)
        b = u @ r / (u @ u)
        s = r - b * u
        t.append(b / math.sqrt(s @ s / d / (u @ u)))
    t = np.array(t)
    B = t ** 2 / (t ** 2 + d)
    M = np.abs(t).max()
    V = np.abs(np.diff(np.arcsin(np.sqrt(B)))).sum()
    p = 2 * (stats.t.sf(M, d) + V * math.exp((d - 1) / 2 * math.log(1 - M ** 2 / (d + M ** 2)) + gammaln(d / 2 + .5) - gammaln(d / 2)) / (2 * math.sqrt(math.pi)))
    u = np.mean([np.maximum(x - a, 0) for a in g], 0)
    u = u - Q @ (Q.T @ u)
    b = u @ r / (u @ u)
    s = r - b * u
    ts = b / math.sqrt(s @ s / d / (u @ u))
    return dict(stat=float(M), p=float(min(p, 1)), at=float(g[int(np.argmax(np.abs(t)))]), score=(float(ts), float(2 * stats.t.sf(abs(ts), d))), g=g, t=t)


# ================================================================ breaks in quantile regressions
@jit
def _bbmax(n, k, taus, B, seed):
    """Suprema of the bridge for one quantile and over the quantiles (largest over k coefficients), with uniform errors."""
    np.random.seed(seed)
    m = len(taus)
    S, D = np.empty((B, m)), np.empty(B)
    for b in range(B):
        M = np.zeros(m)
        for _ in range(k):
            u = np.random.random(n)
            for i in range(m):
                t = taus[i]
                s = 0.
                for j in range(n):
                    s += t - (u[j] < t)
                c = 0.
                for j in range(n):
                    c += t - (u[j] < t)
                    v = abs(c - s * (j + 1) / n) / np.sqrt(n * t * (1 - t))
                    if v > M[i]:
                        M[i] = v
        S[b] = M
        D[b] = np.max(M * np.sqrt(taus * (1 - taus)))
    return S, D


def _sub(y, X, tau):
    """Largest distance of the subgradient process from its bridge (Qu 2008)."""
    from . import qr
    n, k = X.shape
    b = qr.wrq(ca(X), ca(y), tau, np.ones(n))
    psi = tau - (y - X @ b < 1e-9 * np.std(y))
    w, U = np.linalg.eigh(X.T @ X)
    H = np.cumsum((X @ (U / np.sqrt(np.maximum(w, 1e-12 * w.max()))) @ U.T) * psi[:, None], 0)
    P = np.abs(H - np.arange(1, n + 1)[:, None] / n * H[-1])
    return P.max(1), b


def qtests(y, X, taus, B=2000, seed=1):
    """SQ for each quantile and DQ over the quantiles, null of constant coefficients."""
    n, k = X.shape
    P = [_sub(y, X, t)[0] for t in taus]
    T = np.asarray(taus, float)
    S, D = _bbmax(min(n, 400), k, T, B, seed)
    out = []
    for i, t in enumerate(T):
        v = P[i].max() / math.sqrt(t * (1 - t))
        out.append((float(t), float(v), float((np.sum(S[:, i] >= v) + 1) / (B + 1)), float(np.quantile(S[:, i], .95)), int(P[i].argmax()) + 1))
    v = max(p.max() for p in P)
    return out, (float(v), float((np.sum(D >= v) + 1) / (B + 1)), float(np.quantile(D, .95))), np.array(P) / np.sqrt(T * (1 - T))[:, None], S


def qbreaks(y, X, taus, M=2, trim=.15, cb=None):
    """Oka and Qu (2011): dates of the breaks in one or several quantiles, by global minimisation on a grid of dates and refinement around it."""
    from . import qr
    n, k = X.shape
    h = max(int(trim * n), k + 3)
    M = min(M, n // h - 1)
    if M < 1:
        raise ModelError("The sample is too short for a break with this smallest regime.")
    T = np.asarray(taus, float)
    step = max(1, n // 90)
    pos = np.unique(np.r_[0, np.arange(h, n - h + 1, step), n])
    X, y = ca(X), ca(y)
    one = np.ones(n)
    memo = {}

    def loss(a, b):
        if (a, b) not in memo:
            v = 0.
            for t in T:
                c = qr.wrq(X[a:b], y[a:b], t, one[a:b])
                u = y[a:b] - X[a:b] @ c
                v += np.sum(u * (t - (u < 0)))
            memo[a, b] = float(v)
        return memo[a, b]
    m = len(pos)
    pairs = [(i, j) for i in range(m) for j in range(i + 1, m) if pos[j] - pos[i] >= h]
    C = np.full((m, m), np.inf)
    with ThreadPoolExecutor(4) as ex:
        for q, (p, v) in enumerate(zip(pairs, ex.map(lambda p: loss(int(pos[p[0]]), int(pos[p[1]])), pairs))):
            C[p] = v
            if cb and q % 200 == 0:
                cb(q / len(pairs))
    out = [dict(b=[], loss=loss(0, n))]
    F, P = {0: C[0].copy()}, {}
    for r in range(1, M + 1):
        A = F[r - 1][:, None] + C
        P[r], F[r] = np.argmin(A, 0), np.min(A, 0)
        if not np.isfinite(F[r][-1]):
            break
        b, e = [], m - 1
        for i in range(r, 0, -1):
            e = int(P[i][e])
            b.append(int(pos[e]))
        b = b[::-1]
        v = F[r][-1]
        for _ in range(4):
            old = v
            for i in range(r):
                g = [0] + b + [n]
                for c in range(max(g[i] + h, b[i] - step), min(g[i + 2] - h, b[i] + step) + 1):
                    w = loss(g[i], c) + loss(c, g[i + 2]) - loss(g[i], g[i + 1]) - loss(g[i + 1], g[i + 2]) if c != g[i + 1] else 0.
                    if w < -1e-10:
                        b[i], v = c, v + w
                        g = [0] + b + [n]
            if v >= old - 1e-10:
                break
        out.append(dict(b=b, loss=float(v)))
    return out, h


def qseq(y, X, tau, b, level=.05, B=2000, seed=1):
    """One more break inside the segments (Qu 2008; Oka and Qu 2011): largest SQ over the segments, p-value for their number."""
    n, k = X.shape
    g = [0] + list(b) + [n]
    v = [_sub(y[a:c], X[a:c], tau)[0].max() / math.sqrt(tau * (1 - tau)) for a, c in zip(g[:-1], g[1:]) if c - a > 2 * k + 6]
    if not v:
        return 0., 1.
    S = np.sort(_bbmax(min(n, 400), k, np.array([float(tau)]), B, seed)[0][:, 0])
    s = max(v)
    p = 1 - (np.searchsorted(S, s, side="left") / B) ** len(v)
    return float(s), float(max(p, 1 / B))


def qregimes(y, X, tau, b, names, level=.95):
    """Coefficients of each regime with intervals, and intervals of the dates."""
    from . import qr
    n, k = X.shape
    g = [0] + list(b) + [n]
    B, S, res = [], [], np.empty(n)
    for a, c in zip(g[:-1], g[1:]):
        A, v = ca(X[a:c]), ca(y[a:c])
        m = c - a
        q = qr.wrq(A, v, tau, np.ones(m))
        res[a:c] = v - A @ q
        h = min(qr.bw(tau, m), .98 * min(tau, 1 - tau))
        d = qr.wrq(A, v, tau + h, np.ones(m)) - qr.wrq(A, v, tau - h, np.ones(m))
        f = np.maximum(2 * h / np.maximum(A @ d, 1e-8), 0)
        f = np.minimum(f, np.quantile(f, .95))
        H = np.linalg.pinv((A * f[:, None]).T @ A)
        V = tau * (1 - tau) * H @ (A.T @ A) @ H
        B.append(q)
        S.append((np.sqrt(np.maximum(np.diag(V), 0)), f, A))
    ci = []
    z = stats.norm.ppf(.5 + level / 2)
    from .brk import _q
    for i in range(len(b)):
        d = B[i + 1] - B[i]
        (_, f1, A1), (_, f2, A2) = S[i], S[i + 1]
        p1, p2 = np.mean((A1 @ d) ** 2 * f1), np.mean((A2 @ d) ** 2 * f2)
        o1, o2 = tau * (1 - tau) * np.mean((A1 @ d) ** 2), tau * (1 - tau) * np.mean((A2 @ d) ** 2)
        if min(p1, p2) <= 0:
            ci.append((1, n))
            continue
        a = p1 ** 2 / o1
        lo, hi = (_q(p2 / p1, 1., (o2 / o1), v) / a for v in (.5 + level / 2, .5 - level / 2))
        ci.append((max(1, int(math.floor(b[i] - lo))), min(n, int(math.ceil(b[i] - hi)))))
    return np.array(B), np.array([s[0] for s in S]), ci, res
