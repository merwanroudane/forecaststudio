"""Distributed lags: unrestricted, polynomial, smooth, geometric, rational and other shapes, with or without autoregressive errors. The same code serves the MIDAS equations."""
import math
import numpy as np
from scipy import optimize, stats
from scipy.interpolate import CubicSpline
from scipy.special import gammaln
from .base import ModelError
from .lsq import LS

KIND = {"free": "Unrestricted lags", "almon": "Almon, polynomial", "shiller": "Shiller, smooth lags", "spline": "Cubic spline", "step": "Steps", "arith": "Arithmetic, Fisher", "invv": "Inverted V, De Leeuw", "equal": "Equal weights",
        "expal": "Exponential Almon", "beta": "Beta weights", "gamma": "Gamma, Schmidt", "pascal": "Pascal, Solow",
        "geom": "Geometric, maximum likelihood", "koyck": "Koyck transformation, least squares", "koyckiv": "Koyck transformation, instruments", "rational": "Rational, Jorgenson"}
LIN = ("free", "almon", "spline", "step", "arith", "invv", "equal")
NLIN = ("expal", "beta", "gamma", "pascal")
REC = ("koyck", "koyckiv", "rational")
INF = ("geom",) + REC
PN = {"expal": ("θ1", "θ2"), "beta": ("θ1", "θ2"), "gamma": ("a", "λ"), "pascal": ("r", "λ")}


def lags(x, q, a=0):
    """Columns x(t-a) ... x(t-q); empty before the sample."""
    n = len(x)
    A = np.full((n, max(q - a + 1, 0)), np.nan)
    for i, j in enumerate(range(a, q + 1)):
        A[j:, i] = x[:n - j]
    return A


def shape(kind, q, deg=2, near=False, far=False, pc=3):
    """Lag weights = H times the free coefficients. Returns H, the names of the coefficients, and for the polynomial the map to its usual coefficients."""
    j = np.arange(q + 1.)
    if kind == "free":
        return np.eye(q + 1), [f"lag {i}" for i in range(q + 1)], None
    if kind == "equal":
        return np.ones((q + 1, 1)), ["weight"], None
    if kind == "arith":
        return (q + 1 - j)[:, None], ["slope"], None
    if kind == "invv":
        return np.minimum(j + 1, q + 1 - j)[:, None], ["slope"], None
    if kind == "step":
        k = min(pc, q + 1)
        g = np.minimum((j * k / (q + 1)).astype(int), k - 1)
        return (g[:, None] == np.arange(k)).astype(float), [f"lags {int(j[g == i][0])} to {int(j[g == i][-1])}" for i in range(k)], None
    if kind == "spline":
        k = min(max(pc, 2), q + 1)
        if k < 3:
            return np.column_stack([1 - j / max(q, 1), j / max(q, 1)])[:, :k], [f"weight at lag {v:g}" for v in (0, q)][:k], None
        u = np.linspace(0, q, k)
        return CubicSpline(u, np.eye(k), bc_type="natural")(j), [f"weight at lag {v:.3g}" for v in u], None
    deg = min(deg, q)                                        # polynomial
    P = np.vander(j, deg + 1, increasing=True)
    C = [np.vander([v], deg + 1, increasing=True)[0] for v, b in ((-1., near), (q + 1., far)) if b]
    if len(C) >= deg + 1:
        raise ModelError("The end restrictions leave no free coefficient. Raise the degree of the polynomial.")
    N = np.eye(deg + 1)
    if C:
        N = np.linalg.svd(np.array(C))[2][len(C):].T
    Q, r = np.linalg.qr(P @ N)
    return Q, [f"orthogonal term {i}" for i in range(Q.shape[1])], N @ np.linalg.inv(r)


def curve(kind, th, q):
    """Weights that add up to one."""
    j = np.arange(q + 1.)
    if kind == "expal":
        a = th[0] * j + th[1] * j ** 2
    elif kind == "beta":
        u = (j + 1) / (q + 2)
        a = (th[0] - 1) * np.log(u) + (th[1] - 1) * np.log1p(-u)
    elif kind == "gamma":
        a = th[0] * np.log(j + 1) + j * math.log(th[1])
    else:
        a = gammaln(th[0] + j) - gammaln(j + 1) + j * math.log(th[1])
    a = np.exp(a - a.max())
    return a / a.sum()


def _starts(kind, q):
    if kind == "expal":
        s = max(q, 1)
        return [(-v / s, -c / s ** 2) for v in (0., 4., -4.) for c in (0., 5.)], ([-60. / s, -60. / s ** 2], [60. / s, 20. / s ** 2])
    if kind == "beta":
        return [(1., 1.), (1., 4.), (2., 5.), (3., 3.), (5., 1.5)], ([.02, .02], [80., 80.])
    if kind == "gamma":
        return [(0., .5), (0., .9), (1., .6), (3., .5), (1., .9)], ([0., .001], [30., .9999])
    return [(1., .5), (1., .9), (2., .6), (4., .5), (2., .85)], ([.05, .001], [60., .9999])


def _pw(A, r):
    """Prais-Winsten transform."""
    B = A.copy()
    B[1:] = A[1:] - r * A[:-1]
    B[0] = A[0] * math.sqrt(1 - r * r)
    return B


def _ls(Z, y):
    b = np.linalg.lstsq(Z, y, rcond=1e-11)[0]
    return b, y - Z @ b


class Eq:
    """y = F d + sum over v of W_v B_v + u. W: matrices of lags without empty cells."""

    def __init__(s, y, F, Fn, W, vn, kind="almon", deg=2, near=False, far=False, pc=3, tight=None, ar=False, vce="ols", bw=None):
        s.y, s.F, s.Fn, s.W, s.vn, s.kind, s.ar, s.vce, s.bw = y, F, list(Fn), W, list(vn), kind, ar, vce, bw
        s.deg, s.near, s.far, s.pc, s.tight = deg, near, far, pc, tight
        s.n = len(y)
        s.q = [w.shape[1] - 1 for w in W]
        s.rho, s.edf, s.poly = 0., None, None
        nf = F.shape[1]
        if kind in LIN or kind == "shiller":
            H = [shape("free" if kind == "shiller" else kind, q, deg, near, far, pc) for q in s.q]
            Z = np.column_stack([F] + [w @ h[0] for w, h in zip(W, H)])
            s._size(Z.shape[1] if kind != "shiller" else nf + len(W))
            if kind == "shiller":
                b = s._smooth(Z, nf)
            else:
                f = lambda r: _ls(_pw(Z, r), _pw(y, r))[1] / (1 - r * r) ** (.5 / s.n)
                if ar:
                    s.rho = s._rho(lambda r: float(np.sum(f(r) ** 2)))
                b = _ls(_pw(Z, s.rho), _pw(y, s.rho))[0]
            s.names, s.M, o = list(Fn), [], nf
            for v, h, w in zip(vn, H, W):
                r = h[0].shape[1]
                M = np.zeros((w.shape[1], Z.shape[1]))
                M[:, o:o + r] = h[0]
                s.M.append(M)
                s.names += [f"{v}, {a}" for a in h[1]] if kind != "free" and kind != "shiller" else [v if i == 0 else f"{v}(-{i})" for i in range(r)]
                o += r
            if kind == "almon":
                s.poly = [(h[2], M[:, :]) for h, M in zip(H, s.M)]
                s.pt = [h[2] for h in H]
            s.b, s.G = b, Z
            s.th = np.zeros(0)
        else:
            s._size(nf + len(W) * 3)
            s._nonlin()
        s.B = [None] * len(W)
        s._close()

    def _size(s, k):
        if s.n < k + 4:
            raise ModelError(f"The equation has {k} coefficients for {s.n} periods. Use fewer lags, fewer variables or a shape with fewer coefficients.")

    @staticmethod
    def _rho(f):
        g = np.linspace(-.95, .98, 40)
        i = int(np.argmin([f(r) for r in g]))
        return float(optimize.minimize_scalar(f, bounds=(max(-.999, g[i] - .06), min(.9995, g[i] + .06)), method="bounded", options=dict(xatol=1e-10)).x)

    def _smooth(s, Z, nf):
        """Least squares with a penalty on the differences of order deg + 1 of the weights (Shiller 1973)."""
        R = []
        o = nf
        for w in s.W:
            r = w.shape[1]
            D = np.diff(np.eye(r), min(s.deg + 1, r - 1), axis=0)
            A = np.zeros((len(D), Z.shape[1]))
            A[:, o:o + r] = D * w.std(0).mean()
            R.append(A)
            o += r
        R = np.vstack(R)
        K = R.T @ R

        def fit(k, r):
            z, y = _pw(Z, r), _pw(s.y, r)
            A = np.linalg.inv(z.T @ z + k * s.n * K)
            b = A @ z.T @ y
            h = float(np.trace(A @ z.T @ z))
            e = y - z @ b
            return b, float(e @ e), h, A, z
        gcv = lambda k, r: s.n * fit(k, r)[1] / max(s.n - fit(k, r)[2], 1e-3) ** 2
        g = 10. ** np.arange(-5, 6.01, .25)
        for _ in range(4 if s.ar else 1):
            k = s.tight if s.tight else float(min(g, key=lambda v: gcv(v, s.rho)))
            if s.ar:
                s.rho = s._rho(lambda r: fit(k, r)[1] / (1 - r * r) ** (1 / s.n))
        s.k_ = k
        b, _, s.edf, s.A, _ = fit(k, s.rho)
        s.path = [(v, fit(v, s.rho)[2], gcv(v, s.rho)) for v in g]
        return b

    def _nonlin(s):
        y, F, W, k = s.y, s.F, s.W, s.kind
        nv, a = len(W), int(s.ar)
        sd = [w.std() + 1e-300 for w in W]

        def Zs(th):
            return np.column_stack([F] + [w @ curve(k, th[2 * i:2 * i + 2], q) for i, (w, q) in enumerate(zip(W, s.q))])

        def f(p):
            r = p[-1] if a else 0.
            Z, v = Zs(p), y
            if a:
                Z, v = _pw(Z, r), _pw(y, r)
            return _ls(Z, v)[1] / (1 - r * r) ** (.5 / s.n)
        T = [_starts(k, q) for q in s.q]
        lo, hi = np.r_[tuple(t[1][0] for t in T) + (([-.995],) if a else ())], np.r_[tuple(t[1][1] for t in T) + (([.995],) if a else ())]
        best = None
        sc = np.maximum(np.abs(np.array([t[0][-1] for t in T])).ravel(), .02)
        sc = np.r_[sc, 1.] if a else sc
        L = sorted((np.r_[tuple(t[0][i] for t in T) + (([.3],) if a else ())] for i in range(len(T[0][0]))), key=lambda p: float(np.sum(f(p) ** 2)))
        for p in L[:3]:
            r = optimize.least_squares(f, np.clip(p, lo + 1e-9 * (hi - lo), hi - 1e-9 * (hi - lo)), bounds=(lo, hi), x_scale=sc, xtol=1e-12, ftol=1e-13, gtol=1e-10, max_nfev=300)
            if best is None or r.cost < best.cost:
                best = r
        p = best.x
        s.rho = float(p[-1]) if a else 0.
        s.th = p[:2 * nv]
        Z = Zs(p)
        b = _ls(_pw(Z, s.rho), _pw(y, s.rho))[0]
        nf = F.shape[1]
        m = nf + 3 * nv
        s.names, s.M = list(s.Fn), []
        s.edge = []
        G = [F]
        s.b = np.r_[b[:nf], np.zeros(3 * nv)]
        for i, (w, q) in enumerate(zip(W, s.q)):
            t, c = s.th[2 * i:2 * i + 2], b[nf + i]
            M = np.zeros((q + 1, m))
            o = nf + 3 * i
            M[:, o] = curve(k, t, q)
            for u in range(2):
                h = 1e-5 * max(abs(t[u]), sc[2 * i + u])
                t1, t0 = t.copy(), t.copy()
                t1[u], t0[u] = min(t[u] + h, hi[2 * i + u]), max(t[u] - h, lo[2 * i + u])
                M[:, o + 1 + u] = c * (curve(k, t1, q) - curve(k, t0, q)) / (t1[u] - t0[u])
                if t[u] - lo[2 * i + u] < 1e-4 * (hi - lo)[2 * i + u] or hi[2 * i + u] - t[u] < 1e-4 * (hi - lo)[2 * i + u]:
                    s.edge.append(f"{PN[k][u]} of {s.vn[i]}")
                    M[:, o + 1 + u] = 0
            s.b[o:o + 3] = c, *t
            s.M.append(M)
            G.append(w @ M[:, o:o + 3])
            s.names += [f"{s.vn[i]}, sum of the weights", f"{PN[k][0]} of {s.vn[i]}", f"{PN[k][1]} of {s.vn[i]}"]
        s.G = np.column_stack(G)

    def _close(s):
        """Residuals, covariance and criteria from the regression on the derivatives."""
        nf = s.F.shape[1]
        if s.kind in NLIN:
            s.B = [s.b[nf + 3 * i] * curve(s.kind, s.th[2 * i:2 * i + 2], q) for i, q in enumerate(s.q)]
        else:
            s.B = [M @ s.b for M in s.M]
        s.u = s.y - s.F @ s.b[:nf] - sum(w @ b for w, b in zip(s.W, s.B))
        s.e = _pw(s.u, s.rho)
        z = _pw(s.G, s.rho)
        s.free = np.flatnonzero(np.abs(z).max(0) > 1e-12)
        s.V = np.zeros((len(s.b), len(s.b)))
        if s.kind == "shiller":
            m = s.ls = LS(s.e + z @ s.b, z, s.names, "ols")
            m.e, m.b, m.fit = s.e.copy(), s.b.copy(), z @ s.b
            m.ssr = float(s.e @ s.e)
            m.df = max(s.n - s.edf, 1.)
            m.s2 = m.ssr / m.df
            m.ll = -s.n / 2 * (math.log(2 * math.pi * m.ssr / s.n) + 1)
            m.P = s.A
            w = m.cov(s.vce, s.bw) if s.vce != "ols" else m.s2 * s.A @ z.T @ z @ s.A
            m.V = s.V = w
            m.se = np.sqrt(np.diag(w))
        else:
            z, f = z[:, s.free], s.free
            sc = np.sqrt((z ** 2).sum(0))
            w, U = np.linalg.eigh((z / sc).T @ (z / sc))
            s.weak = bool(w[0] < 1e-10 * w[-1])
            if s.weak and s.kind in NLIN:                    # shape not identified: keep the scale only
                f = s.free = np.array([i for i in f if not any(i in (nf + 3 * v + 1, nf + 3 * v + 2) for v in range(len(s.W)))])
                z = _pw(s.G, s.rho)[:, f]
            s.ls = LS(s.e + z @ s.b[f], z, [s.names[i] for i in f], s.vce, s.bw)
            s.V[np.ix_(f, f)] = s.ls.V
        s.se = np.sqrt(np.maximum(np.diag(s.V), 0))
        s.ssr = float(s.e @ s.e)
        s.k = (s.edf if s.kind == "shiller" else len(s.b)) + int(s.ar)
        s.ll = -s.n / 2 * (math.log(2 * math.pi * s.ssr / s.n) + 1) + .5 * math.log(1 - s.rho ** 2)
        s.sig = s.ssr / max(s.n - s.k, 1)
        s.r2 = 1 - float(s.u @ s.u) / float(np.sum((s.y - s.y.mean()) ** 2))

    # what the pages read
    def ic(s):
        return crit(s.ll, s.k, s.n)

    def weights(s, i, H=None):
        B, M = s.B[i], s.M[i]
        return B, M

    def lag(s, i, H=None):
        """Weights with standard errors, cumulated weights, long run, mean and median lag."""
        return summary(*s.weights(i, H), s.V)

    def predict(s, F, W):
        """Conditional mean of new rows and the variance from the uncertain coefficients."""
        f = F @ s.b[:F.shape[1]] + sum(w @ b for w, b in zip(W, s.B))
        g = np.zeros((len(F), len(s.b)))
        g[:, :F.shape[1]] = F
        for w, M in zip(W, s.M):
            g += w @ M
        return f, np.einsum("ij,jk,ik->i", g, s.V, g)


def crit(ll, k, n):
    a = -2 * ll
    return {"AIC": a + 2 * k, "BIC": a + k * math.log(n), "HQ": a + 2 * k * math.log(math.log(n)), "AICc": a + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)}


def summary(B, M, V):
    S = M @ V @ M.T
    j = np.arange(len(B))
    C = np.tril(np.ones((len(B), len(B))))
    q = lambda g: float(np.sqrt(max(g @ S @ g, 0)))
    L = float(B.sum())
    o = np.ones(len(B))
    r = dict(b=B, se=np.sqrt(np.maximum(np.diag(S), 0)), cum=C @ B, cse=np.sqrt(np.maximum(np.diag(C @ S @ C.T), 0)), lr=L, lse=q(o), S=S)
    if abs(L) > 1e-12:
        m = float(j @ B) / L
        r.update(mean=m, mse=q((j - m) / L))
        c = r["cum"] / L
        i = int(np.argmax(c >= .5)) if (c >= .5).any() else len(B) - 1
        r["median"] = 0. if i == 0 else i - 1 + (.5 - c[i - 1]) / (c[i] - c[i - 1])
        k = int(np.argmax(c >= .9)) if (c >= .9).any() else len(B) - 1
        r["p90"] = k
        w = B / L
        r["sd"] = float(np.sqrt(max(w @ (j - m) ** 2, 0)))
    else:
        r.update(mean=np.nan, mse=np.nan, median=np.nan, p90=np.nan, sd=np.nan)
    r["share"] = r["cum"] / L if abs(L) > 1e-12 else np.full(len(B), np.nan)
    return r


# ================================================================ the time-series model
class DL:
    """One equation on consecutive periods. X: columns named xn; those in `on` have lags, the others enter as they are."""
    order, seas = (0, 0, 0), (0, 0, 0)
    ndif = 0
    trend = "mean"

    def __init__(s, y, X, xn, on, q, kind="almon", det="c", p=1, s_=1, shift=0, start=0, hz=None, yn="y", **kw):
        s.raw, s.X, s.xn, s.on, s.kind, s.det, s.kw, s.s, s.shift, s.yn = np.asarray(y, float), X, list(xn), [v for v in on if v in xn], kind, det, kw, s_, shift, yn
        if not s.on:
            raise ModelError("The regressors do not vary in this part of the sample.")
        q = [q] * len(s.on) if np.isscalar(q) else [a for v, a in zip(on, q) if v in xn]
        s.qs, s.p = list(q), (1 if kind in ("koyck", "koyckiv") else p if kind == "rational" else 0)
        s.start = start
        s._fit()

    def _fix(s, t0, n):
        """Deterministic terms and the regressors without lags."""
        t = np.arange(t0, t0 + n) + 1. + s.shift
        C, N = [], []
        if s.det != "n":
            C, N = [np.ones(n)], ["Constant"]
        if s.det in ("ct", "ctt"):
            C.append(t)
            N.append("Trend")
        if s.det == "ctt":
            C.append(t ** 2)
            N.append("Trend²")
        return np.column_stack(C) if C else np.zeros((n, 0)), N

    def _rows(s, y, X):
        n = len(y)
        F, N = s._fix(0, n)
        o = [i for i, v in enumerate(s.xn) if v not in s.on]
        F, N = np.column_stack([F, X[:, o]]) if o else F, N + [s.xn[i] for i in o]
        if s.kind == "geom":
            W = [np.nan_to_num(lags(X[:, s.xn.index(v)], min(n - 1, 400))) for v in s.on]
        else:
            W = [lags(X[:, s.xn.index(v)], q) for v, q in zip(s.on, s.qs)]
        return F, N, W

    def _fit(s):
        y, n = s.raw, len(s.raw)
        F, N, W = s._rows(y, s.X)
        a = max([s.start, s.p] + ([] if s.kind == "geom" else s.qs))
        if n - a < 6:
            raise ModelError("Too few periods for these lags.")
        s.at = np.arange(a, n)
        if s.kind in REC:
            s._rec(y, F, N, W, a)
        elif s.kind == "geom":
            s._geom(y, F, N, W, a)
        else:
            s.eq = Eq(y[a:], F[a:], N, [w[a:] for w in W], s.on, s.kind, **s.kw)
        g = s.eq
        s.n, s.k, s.ll, s.e, s.u, s.names, s.b, s.se, s.V, s.rho, s.r2 = g.n, g.k, g.ll, g.e, g.u, g.names, g.b, g.se, g.V, g.rho, g.r2
        s.y, s.ls, s.ssr = y[a:], g.ls, g.ssr
        s.sigma2, s.loglik, s.npar, s.ic = g.sig, g.ll, g.k, g.ic
        s.bic = s.ic()["BIC"]

    def _rec(s, y, F, N, W, a):
        """Lags of the dependent variable in the equation."""
        Y = lags(y, s.p, 1)
        if s.kind != "rational":
            W = [w[:, :1] for w in W]
        Z = np.column_stack([F, Y] + W)[a:]
        nm = N + [f"{s.yn}(-{i})" for i in range(1, s.p + 1)] + [v if j == 0 else f"{v}(-{j})" for v, w in zip(s.on, W) for j in range(w.shape[1])]
        s.nf, v = F.shape[1], y[a:]
        kw = {k: s.kw.get(k) for k in ("vce", "bw")}
        rho = 0.
        if len(v) < Z.shape[1] + 4:
            raise ModelError(f"The equation has {Z.shape[1]} coefficients for {len(v)} periods. Use fewer lags or fewer variables.")
        if s.kw.get("ar") and s.kind == "rational":          # first period dropped: conditional on it
            f = lambda r: _ls(Z[1:] - r * Z[:-1], v[1:] - r * v[:-1])
            c = [r for r in np.linspace(-.95, .95, 39)]
            i = min(c, key=lambda r: float(np.sum(f(r)[1] ** 2)))
            rho = float(optimize.minimize_scalar(lambda r: float(np.sum(f(r)[1] ** 2)), bounds=(i - .05, min(i + .05, .999)), method="bounded").x)
            m = LS(v[1:] - rho * v[:-1], Z[1:] - rho * Z[:-1], nm, kw["vce"] or "ols", kw["bw"])
            s.at = s.at[1:]
            b, V, e, u = m.b, m.V, m.e, v[1:] - Z[1:] @ m.b
        elif s.kind == "koyckiv":                            # instruments: the first lag of the regressors
            I = np.column_stack([F] + [lags(s.X[:, s.xn.index(q)], 1, 1) for q in s.on] + [w[:, :1] for w in W])[a:]
            m = tsls(v, Z, I, nm, kw["vce"] or "ols", kw["bw"])
            b, V, e, u = m.b, m.V, m.e, m.e
        else:
            m = LS(v, Z, nm, kw["vce"] or "ols", kw["bw"])
            b, V, e, u = m.b, m.V, m.e, m.e
        g = s.eq = type("Rec", (), {})()
        n = len(e)
        ssr = float(e @ e)
        g.n, g.k, g.e, g.u, g.names, g.b, g.V, g.rho, g.ls, g.ssr = n, len(b) + (rho != 0), e, u, nm, b, V, rho, m, ssr
        g.se, g.sig, g.ll = np.sqrt(np.maximum(np.diag(V), 0)), ssr / max(n - g.k, 1), -n / 2 * (math.log(2 * math.pi * ssr / n) + 1)
        yy = y[len(y) - n:]
        g.r2 = 1 - float(u @ u) / float(np.sum((yy - yy.mean()) ** 2))
        g.ic = lambda: crit(g.ll, g.k, n)
        g.al = np.arange(s.nf, s.nf + s.p)
        o = s.nf + s.p
        g.ix = []
        for w in W:
            g.ix.append(np.arange(o, o + w.shape[1]))
            o += w.shape[1]
        g.a = b[g.al]
        z = np.abs(np.roots(np.r_[1, -g.a])) if s.p and np.any(g.a) else np.zeros(1)
        g.mod = float(z.max())
        g.weights = lambda i, H=None: s._psi(i, H or 40)
        g.lag = lambda i, H=None: s._rlag(i, H or 40)

    def _psi(s, i, H):
        """Weights of the infinite lag and their derivatives."""
        g, K = s.eq, len(s.b)
        w, J = np.zeros(H + 1), np.zeros((H + 1, K))
        for j in range(H + 1):
            if j < len(g.ix[i]):
                w[j] += s.b[g.ix[i][j]]
                J[j, g.ix[i][j]] += 1
            for l in range(1, min(j, s.p) + 1):
                w[j] += g.a[l - 1] * w[j - l]
                J[j] += g.a[l - 1] * J[j - l]
                J[j, g.al[l - 1]] += w[j - l]
        return w, J

    def _rlag(s, i, H):
        g = s.eq
        w, J = s._psi(i, H)
        r = summary(w, J, s.V)
        d, be = 1 - g.a.sum(), s.b[g.ix[i]]                  # exact long run and mean lag
        L = be.sum() / d
        G = np.zeros(len(s.b))
        G[g.ix[i]] = 1 / d
        G[g.al] += L / d
        r["lr"], r["lse"] = float(L), float(np.sqrt(max(G @ s.V @ G, 0)))
        r["share"] = r["cum"] / L if L else r["share"]
        if g.mod >= 1:
            r.update(lr=np.nan, lse=np.nan, mean=np.nan, mse=np.nan, median=np.nan, p90=np.nan, share=np.full(len(w), np.nan))
        elif L:
            k = np.arange(1, s.p + 1)
            A, Bj = float(k @ g.a) / d, float(np.arange(len(be)) @ be) / be.sum()
            r["mean"] = A + Bj
            h = np.zeros(len(s.b))
            h[g.al] = k / d + A / d
            h[g.ix[i]] = (np.arange(len(be)) - Bj) / be.sum()
            r["mse"] = float(np.sqrt(max(h @ s.V @ h, 0)))
            c = r["share"]
            w1, _ = s._psi(i, 2000)
            c = np.cumsum(w1) / L
            for q, a in (("median", .5), ("p90", .9)):
                t = int(np.argmax(c >= a)) if (c >= a).any() else None
                r[q] = np.nan if t is None else 0. if t == 0 else t - 1 + (a - c[t - 1]) / (c[t] - c[t - 1])
        return r

    def _geom(s, y, F, N, W, a):
        """Infinite geometric lag with the effect of the unseen past, by maximum likelihood (Klein 1958; Zellner and Geisel 1970)."""
        v, t = y[a:], np.arange(a, len(y))
        nf, nv, kw = F.shape[1], len(W), s.kw
        W = [w[a:] for w in W]
        J = np.arange(W[0].shape[1])
        F = F[a:]

        def Z(l, r=0.):
            A = np.column_stack([F] + [w @ l ** J for w in W] + [l ** (t + 1.)])
            return _pw(A, r) if r else A
        f = lambda l, r=0.: float(np.sum(_ls(Z(l, r), _pw(v, r))[1] ** 2)) / (1 - r * r) ** (1 / len(v))
        G = np.r_[.01, np.arange(.05, .96, .05), .98]
        ar, rho = bool(kw.get("ar")), 0.
        if ar:
            o = min(((l, r) for l in G for r in np.arange(-.8, .96, .2)), key=lambda q: f(*q))
            r = optimize.minimize(lambda q: f(*q) if .001 < q[0] < .995 and abs(q[1]) < .995 else 1e300, o, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-12 * f(*o), maxiter=800))
            l, rho = r.x
        else:
            i = min(G, key=f)
            l = optimize.minimize_scalar(f, bounds=(max(i - .05, .001), min(i + .05, .995)), method="bounded", options=dict(xatol=1e-10)).x
        l, rho = float(l), float(rho)
        A = Z(l)
        b = _ls(_pw(A, rho), _pw(v, rho))[0]
        dl = sum(b[nf + i] * (w[:, 1:] @ (J[1:] * l ** (J[1:] - 1.))) for i, w in enumerate(W)) + b[-1] * (t + 1) * l ** t.astype(float)
        G_ = np.column_stack([A[:, :-1], dl, A[:, -1]])
        g = s.eq = type("Geo", (), {})()
        g.u = v - A @ b
        g.e = _pw(g.u, rho)
        z = _pw(G_, rho)
        g.b = np.r_[b[:-1], l, b[-1]]
        g.names = N + s.on + ["λ", "Effect of the past before the sample"]
        keep = np.flatnonzero(np.sqrt((z ** 2).sum(0)) > 1e-9)
        try:
            g.ls = LS(g.e + z[:, keep] @ g.b[keep], z[:, keep], [g.names[i] for i in keep], kw.get("vce", "ols"), kw.get("bw"))
        except ModelError:
            keep = keep[keep < len(g.b) - 1]
            g.ls = LS(g.e + z[:, keep] @ g.b[keep], z[:, keep], [g.names[i] for i in keep], kw.get("vce", "ols"), kw.get("bw"))
        g.V = np.zeros((len(g.b),) * 2)
        g.V[np.ix_(keep, keep)] = g.ls.V
        g.n, g.k, g.rho, g.ssr = len(v), len(g.b) + ar, rho, float(g.e @ g.e)
        g.se, g.sig = np.sqrt(np.maximum(np.diag(g.V), 0)), g.ssr / max(g.n - g.k, 1)
        g.ll = -g.n / 2 * (math.log(2 * math.pi * g.ssr / g.n) + 1) + .5 * math.log(1 - rho ** 2)
        g.r2 = 1 - float(g.u @ g.u) / float(np.sum((v - v.mean()) ** 2))
        g.ic = lambda: crit(g.ll, g.k, g.n)
        g.l, g.nf = l, nf

        def wt(i, H=None):
            j = np.arange((H or 40) + 1)
            c = g.b[nf + i]
            M = np.zeros((len(j), len(g.b)))
            M[:, nf + i] = l ** j
            M[1:, nf + nv] = c * j[1:] * l ** (j[1:] - 1.)
            return c * l ** j, M

        def lag(i, H=None):
            r = summary(*wt(i, H), g.V)
            c, x = g.b[nf + i], np.zeros(len(g.b))
            x[nf + i], x[nf + nv] = 1 / (1 - l), c / (1 - l) ** 2
            r["lr"], r["lse"] = c / (1 - l), float(np.sqrt(x @ g.V @ x))
            r["share"] = r["cum"] / r["lr"]
            r["mean"], r["mse"] = l / (1 - l), g.se[nf + nv] / (1 - l) ** 2
            r["median"], r["p90"] = (max(math.log(1 - q) / math.log(l) - 1, 0.) for q in (.5, .9))
            r["sd"] = math.sqrt(l) / (1 - l)
            return r
        g.weights, g.lag = wt, lag

    # ---------------------------------------------------------------- what the forecast tabs need
    def label(s):
        k = KIND[s.kind].split(",")[0]
        q = f"{min(s.qs)} to {max(s.qs)}" if len(set(s.qs)) > 1 else str(s.qs[0])
        return f"ADL({s.p}; {', '.join(map(str, s.qs))})" if s.kind == "rational" else k if s.kind in INF else f"{k}, {q} lag{'s' * (s.qs != [1])}"

    def coef(s):
        return s.b

    def resid(s):
        return s.e

    def fitted(s):
        """One period ahead."""
        return s.raw[len(s.raw) - len(s.e):] - s.e

    def renew(s, y, X, shift=0):
        """The same coefficients on other data."""
        m = object.__new__(DL)
        m.__dict__.update(s.__dict__)
        m.raw, m.X, m.shift = np.asarray(y, float), X, s.shift + shift
        return m

    def forecast(s, H, Xf=None, draws=300, seed=1):
        """Point forecasts and standard errors."""
        y, n = s.raw, len(s.raw)
        X = np.vstack([s.X, np.asarray(Xf, float).reshape(H, -1)]) if s.X.shape[1] else np.zeros((n + H, 0))
        g = s.eq
        o = [i for i, v in enumerate(s.xn) if v not in s.on]
        F = np.column_stack([s._fix(0, n + H)[0], X[:, o]])
        ix = [s.xn.index(v) for v in s.on]
        k0 = max(0, n - 1)
        if s.kind in REC:
            def path(b, rho=None):
                r = s.rho if rho is None else rho
                v = np.r_[y, np.zeros(H)]
                c = F @ b[:s.nf]
                for i, q in zip(ix, g.ix):
                    for j, a in enumerate(q):
                        c[j:] += b[a] * X[:n + H - j, i]
                f = lambda t: c[t] + sum(b[a] * v[t - l] for l, a in enumerate(g.al, 1))
                u = y[n - 1] - f(n - 1) if r else 0.
                for h in range(H):
                    v[n + h] = f(n + h) + r ** (h + 1) * u
                return v[n:]
            f = path(s.b)
            psi = np.zeros(H)
            a = np.r_[1, -g.a] if s.rho == 0 else np.convolve(np.r_[1, -g.a], [1, -s.rho])
            for h in range(H):
                psi[h] = (h == 0) - sum(a[l] * psi[h - l] for l in range(1, min(h, len(a) - 1) + 1))
            v = s.sigma2 * np.cumsum(psi ** 2)
            if draws:
                w, U = np.linalg.eigh(s.V)
                B = s.b + np.random.default_rng(seed).standard_normal((min(draws, 60 if H > 12 else 120), len(s.b))) @ (U * np.sqrt(np.maximum(w, 0))).T
                D = np.array([path(b) for b in B]) - f
                v = v + np.minimum((D ** 2).mean(0), 25 * v)
            return f, np.sqrt(v)
        rows = np.arange(k0, n + H)
        if s.kind == "geom":
            J = np.arange(min(n + H, 400))
            c = np.array([sum(g.b[g.nf + a] * float((X[t - J[:t + 1], i] * g.l ** J[:t + 1]).sum()) for a, i in enumerate(ix)) + g.b[-1] * g.l ** (t + 1. + s.shift) for t in rows])
            f, pv = F[rows] @ g.b[:g.nf] + c, np.full(len(rows), s.sigma2 * s.k / s.n)
        else:
            W = [np.column_stack([X[rows - j, i] for j in range(q + 1)]) for i, q in zip(ix, s.qs)]
            f, pv = g.predict(F[rows], W)
        r = s.rho
        u = y[n - 1] - f[0]
        h = np.arange(1, H + 1)
        v = s.sigma2 * (np.cumsum(r ** (2. * (h - 1))) if r else np.ones(H))
        return f[1:] + (r ** h * u if r else 0), np.sqrt(v + pv[1:])


def tsls(y, Z, I, names=None, vce="ols", bw=None):
    """Two-stage least squares. The first stage is kept in .Zh."""
    P = I @ np.linalg.lstsq(I, Z, rcond=1e-11)[0]
    m = LS(y, P, names)
    b = m.b
    m.fit = Z @ b
    m.e = y - m.fit
    m.ssr = float(m.e @ m.e)
    m.s2 = m.ssr / m.df
    m.V = m.cov(vce, bw)
    m.se = np.sqrt(np.diag(m.V))
    with np.errstate(all="ignore"):
        m.t = b / m.se
    m.p = 2 * stats.t.sf(np.abs(m.t), m.df)
    m.r2 = 1 - m.ssr / float(np.sum((y - y.mean()) ** 2))
    m.Zh, m.I = P, I
    return m


# ================================================================ choices
def lengths(y, X, xn, on, Q, det, pmin=0):
    """Unrestricted lags 0..Q on one common sample, the same number for every regressor: criteria, cross validation and general-to-specific tests."""
    out, prev = [], None
    for q in range(Q, pmin - 1, -1):
        try:
            m = DL(y, X, xn, on, q, "free", det, start=Q)
        except ModelError:
            continue
        l = m.ls
        r = dict(q=q, k=l.k, ssr=l.ssr, s2=l.s2, **l.ic(), ar2=l.ar2, cv=float(np.sqrt(np.mean((l.e / np.maximum(1 - l.h, 1e-6)) ** 2))), lr=[float(b.sum()) for b in m.eq.B])
        out.append(r)
    for a, b in zip(out, out[1:]):                          # is the longest lag zero?
        d = a["k"] - b["k"]
        a["F"] = (b["ssr"] - a["ssr"]) / d / a["s2"]
        a["p"] = float(stats.f.sf(a["F"], d, m.n - a["k"]))
        c = out[0]
        a["Fj"] = (b["ssr"] - c["ssr"]) / (c["k"] - b["k"]) / c["s2"]
        a["pj"] = float(stats.f.sf(a["Fj"], c["k"] - b["k"], m.n - c["k"]))
    return out[::-1]


def degrees(y, X, xn, on, Q, D, det, ic="BIC", near=False, far=False, kw={}):
    """Every pair of lag length and polynomial degree on one common sample."""
    T = np.full((D + 1, Q + 1), np.nan)
    for q in range(1, Q + 1):
        for d in range(0, min(D, q) + 1):
            try:
                T[d, q] = DL(y, X, xn, on, q, "almon", det, start=Q, deg=d, near=near, far=far, **kw).ic()[ic]
            except (ModelError, np.linalg.LinAlgError):
                pass
    return T


def degtests(y, X, xn, on, q, D, det, kw={}):
    """Is the highest power needed? From the highest degree down (Anderson 1966; Godfrey and Poskitt 1975)."""
    m = {d: DL(y, X, xn, on, q, "almon", det, deg=d, **kw) for d in range(0, min(D, max(q if np.isscalar(q) else min(q), 0)) + 1)}
    L = []
    for d in sorted(m, reverse=True):
        if d == 0:
            break
        a, b = m[d], m[d - 1]
        k = len(a.b) - len(b.b)
        F = (b.ssr - a.ssr) / k / a.ls.s2
        L.append((d, F, k, a.ls.df, float(stats.f.sf(F, k, a.ls.df)), a.ic()["AIC"], a.ic()["BIC"]))
    return L


def restriction(m, u):
    """Shape m against the unrestricted lags u on the same sample: F test, and a Wald test of the distance between the two sets of weights that uses the covariance of the equation (Kvedaras and Zemlys 2012)."""
    r = {}
    d = u.k - m.k
    if d > .5 and m.n == u.n:
        F = max((m.ssr - u.ssr) / d / (u.ssr / max(u.n - u.k, 1)), 0)
        r["F"], r["pF"], r["df"] = F, float(stats.f.sf(F, d, u.n - u.k)), d
        if m.kind != "shiller" and m.kind not in INF:
            ue, me = getattr(u, "eq", u), getattr(m, "eq", m)
            nf = ue.F.shape[1]
            H = np.zeros((ue.G.shape[1], len(me.free)))
            H[:nf, :] = np.eye(nf, len(m.b))[:, me.free]
            o = nf
            for M in me.M:
                H[o:o + len(M)] = M[:, me.free]
                o += len(M)
            h = u.b - np.r_[m.b[:nf], np.concatenate(me.B)]
            P = u.ls.P
            D = np.eye(len(h)) - H @ np.linalg.pinv(H.T @ np.linalg.solve(P, H)) @ H.T @ np.linalg.inv(P)
            S = D @ u.ls.V @ D.T
            c = np.sqrt(np.maximum(np.diag(u.ls.V), 1e-300))
            w, U = np.linalg.eigh(S / np.outer(c, c))
            i = np.argsort(-w)[:int(round(d))]
            i = i[w[i] > 1e-9 * w.max()]
            W = float((((h / c) @ U[:, i]) ** 2 / w[i]).sum())
            r["W"], r["pW"], r["dW"] = W, float(stats.chi2.sf(W, len(i))), len(i)
    return r


def leads(y, X, xn, on, q, det, L=2, vce="ols", bw=None):
    """Future values of the regressors in the equation: Sims (1972). They do not matter when y does not act back on x."""
    n = len(y)
    m0 = DL(y, X, xn, on, q, "free", det)
    C, N = [], []
    for v in on:
        x = X[:, xn.index(v)]
        for l in range(1, L + 1):
            C.append(np.r_[x[l:], np.full(l, np.nan)])
            N.append(f"{v}(+{l})")
    Z = np.column_stack([m0.eq.G, np.column_stack(C)[m0.at]])
    ok = np.isfinite(Z).all(1)
    m = LS(m0.y[ok], Z[ok], m0.names + N, vce, bw)
    k, R = m0.eq.G.shape[1], []
    if len(on) > 1:
        w = m.wald(m.pick(range(k, m.k)))
        R.append(("All together", w["F"], w["df"], m.df, w["p"]))
    for i, v in enumerate(on):
        w = m.wald(m.pick(range(k + i * L, k + (i + 1) * L)))
        R.append((v, w["F"], w["df"], m.df, w["p"]))
    return R, m, k


def jtests(ms):
    """Davidson and MacKinnon (1981): fitted values of the model of the column added to the model of the line. Models without autoregressive errors on one sample."""
    P = np.full((len(ms), len(ms)), np.nan)
    for i, a in enumerate(ms):
        for j, b in enumerate(ms):
            if i == j:
                continue
            f = b.y - b.u
            try:
                m = LS(a.y, np.column_stack([a.ls.Z, f - (a.y - a.u)]), None, a.kw.get("vce") or "ols", a.kw.get("bw"))
                if np.std(f - (a.y - a.u)) > 1e-7 * np.std(a.y):
                    P[i, j] = m.p[-1]
            except ModelError:
                pass
    return P


# ================================================================ ADL typology
CASE = {"adl": ("General dynamic model", "y(t) = α y(t−1) + β₀ x(t) + β₁ x(t−1)"), "static": ("Static regression", "α = 0, β₁ = 0"), "ar": ("Own past only", "β₀ = β₁ = 0"), "diff": ("Growth rates", "α = 1, β₁ = −β₀"),
        "lead": ("Leading indicator", "α = 0, β₀ = 0"), "pa": ("Partial adjustment", "β₁ = 0"), "dl": ("Distributed lag", "α = 0"), "dead": ("Dead start", "β₀ = 0"), "hom": ("Error correction, long run of one", "α + Σ(β₀ + β₁) = 1"), "cf": ("Common factor, AR(1) errors", "β₁ = −α β₀")}


def _cases(k):
    """Restrictions R b = r on (α, β0 of every x, β1 of every x)."""
    z, I = np.zeros((k, 1)), np.eye(k)
    a = np.r_[1., np.zeros(2 * k)][None]
    b0, b1 = np.hstack([z, I, 0 * I]), np.hstack([z, 0 * I, I])
    return {"static": (np.vstack([a, b1]), np.zeros(k + 1)), "ar": (np.vstack([b0, b1]), np.zeros(2 * k)), "diff": (np.vstack([a, b0 + b1]), np.r_[1., np.zeros(k)]), "lead": (np.vstack([a, b0]), np.zeros(k + 1)),
            "pa": (b1, np.zeros(k)), "dl": (a, np.zeros(1)), "dead": (b0, np.zeros(k)), "hom": (np.ones((1, 2 * k + 1)), np.ones(1))}


def typology(y, X, F, Fn, xn, yn="y", vce="ols", bw=None, n1=None):
    """The nine special cases of ADL(1, 1), Hendry, Pagan and Sargan (1984). n1: first period of the forecast comparison."""
    n, k = len(y), X.shape[1]
    Z = np.column_stack([F[1:], y[:-1], X[1:], X[:-1]])
    nm = list(Fn) + [f"{yn}(-1)"] + list(xn) + [f"{v}(-1)" for v in xn]
    v = y[1:]
    nf = F.shape[1]
    g = LS(v, Z, nm, vce, bw)
    pad = lambda R: np.hstack([np.zeros((len(R), nf)), R])

    def rls(R, r, a, b):
        """Restricted least squares on rows a:b."""
        p = np.linalg.pinv(R) @ r
        H = np.linalg.svd(R)[2][len(R):].T
        q = _ls(Z[a:b] @ H, v[a:b] - Z[a:b] @ p)[0]
        return p + H @ q, H

    def cf(a, b):
        def f(al):
            al = float(al)
            c, e = _ls(np.column_stack([F[1:][a:b] if nf else np.zeros((b - a, 0)), (X[1:] - al * X[:-1])[a:b]]), v[a:b] - al * y[:-1][a:b])
            return c, float(e @ e)
        G = np.linspace(-.98, 1.02, 51)
        i = min(G, key=lambda u: f(u)[1])
        al = float(optimize.minimize_scalar(lambda u: f(u)[1], bounds=(i - .05, i + .05), method="bounded", options=dict(xatol=1e-9)).x)
        c = f(al)[0]
        return np.r_[c[:nf], al, c[nf:], -al * c[nf:]]
    C = _cases(k)
    out = []
    s2 = g.s2
    for c in CASE:
        if c == "adl":
            b, m, t = g.b, 0, {}
            K = g.k
        elif c == "cf":
            b, m = cf(0, n - 1), k
            K = g.k - k
            h = g.b[nf + 1 + k:] + g.b[nf] * g.b[nf + 1:nf + 1 + k]
            J = np.zeros((k, g.k))
            J[:, nf] = g.b[nf + 1:nf + 1 + k]
            J[np.arange(k), nf + 1 + np.arange(k)] = g.b[nf]
            J[np.arange(k), nf + 1 + k + np.arange(k)] = 1
            w = float(h @ np.linalg.solve(J @ g.V @ J.T, h))
            t = dict(stat=w / k, p=float(stats.chi2.sf(w, k)), df=k)
        else:
            R, r = pad(C[c][0]), C[c][1]
            b, _ = rls(R, r, 0, n - 1)
            m, K = len(R), g.k - len(R)
            w = g.wald(R, r)
            t = dict(stat=w["F"], p=w["p"], df=m)
        e = v - Z @ b
        ssr = float(e @ e)
        ll = -(n - 1) / 2 * (math.log(2 * math.pi * ssr / (n - 1)) + 1)
        q = dict(case=c, b=b, ssr=ssr, k=K, m=m, e=e, ll=ll, s=math.sqrt(ssr / (n - 1 - K)), **crit(ll, K, n - 1), **t)
        if m:
            q["lr"] = 2 * (g.ll - ll)
            q["plr"] = float(stats.chi2.sf(max(q["lr"], 0), m))
        a, d = b[nf], b[nf + 1:nf + 1 + k] + b[nf + 1 + k:]
        q["alpha"], q["long"] = a, d / (1 - a) if abs(1 - a) > 1e-8 else np.full(k, np.nan)
        r1 = float(e[1:] @ e[:-1]) / ssr
        q["rho"] = r1
        if n1 and n1 - 1 > g.k + 3:                          # static and dynamic forecasts of the last part
            a = n1 - 1
            try:
                bb = cf(0, a) if c == "cf" else _ls(Z[:a], v[:a])[0] if c == "adl" else rls(R, r, 0, a)[0]
                st_ = Z[a:] @ bb
                dy, last = np.zeros(n - 1 - a), y[n1 - 1]
                for h in range(len(dy)):
                    z = Z[a + h].copy()
                    z[nf] = last
                    last = dy[h] = z @ bb
                q["st"], q["dy"] = st_, dy
            except np.linalg.LinAlgError:
                pass
        out.append(q)
    return g, out


def comfac(m, nf, p, k, q):
    """Common factors in ADL(p; q, ..., q) with q >= p: beta_j = -alpha_j beta_0 for j = 1..p when q = p. Wald test."""
    b, K = m.b, m.k
    al = np.arange(nf, nf + p)
    h, J = [], []
    for i in range(k):
        o = nf + p + i * (q + 1)
        for j in range(1, p + 1):
            g = np.zeros(K)
            h.append(b[o + j] + b[al[j - 1]] * b[o])
            g[o + j], g[al[j - 1]], g[o] = 1, b[o], b[al[j - 1]]
            J.append(g)
    h, J = np.array(h), np.array(J)
    W = float(h @ np.linalg.pinv(J @ m.V @ J.T) @ h)
    return W, len(h), float(stats.chi2.sf(W, len(h)))


def durbin(m, j, p1=1):
    """Durbin's h and his alternative test. j: column of the first lag of the dependent variable."""
    e, n = m.e, m.n
    r = float(e[1:] @ e[:-1]) / m.ssr
    v = 1 - n * m.P[j, j] * m.s2
    h = r * math.sqrt(n / v) if v > 0 else np.nan
    a = LS(e[1:], np.column_stack([m.Z[1:], e[:-1]]))
    return (h, float(2 * stats.norm.sf(abs(h))) if np.isfinite(h) else np.nan), (float(a.t[-1]), float(a.p[-1])), r


def exogenous(y, X, xn, F, Fn, p, qs, more=2):
    """Exogeneity in an ADL equation: residuals of the marginal models in the equation (Wu 1973; Engle, Hendry and Richard 1983), no feedback from y (Granger 1969), and the squared residuals (Engle and Hendry 1993)."""
    k, L = X.shape[1], max([p] + list(qs)) + more
    a = L
    W = [lags(X[:, i], qs[i])[a:] for i in range(k)]
    Z = np.column_stack([F[a:], lags(y, p, 1)[a:]] + W)
    m = LS(y[a:], Z)
    I = np.column_stack([F[a:], lags(y, L, 1)[a:]] + [lags(X[:, i], L, 1)[a:] for i in range(k)])
    out, S, V2 = [], [], []
    for i in range(k):
        q = LS(X[a:, i], I)
        S.append(q.e)
        o = F.shape[1]
        w = q.wald(q.pick(range(o, o + L)))
        out.append((xn[i], "strong", w["F"], w["df"], q.df, w["p"]))
        s2 = q.e ** 2
        V2.append(s2 - s2.mean())
        V2.append((s2 - s2.mean()) * X[a:, i])
    b = LS(y[a:], np.column_stack([Z] + S))
    w = b.wald(b.pick(range(Z.shape[1], b.k)))
    weak = ("weak", w["F"], w["df"], b.df, w["p"])
    try:
        c = LS(y[a:], np.column_stack([Z] + V2))
        w = c.wald(c.pick(range(Z.shape[1], c.k)))
        sup = ("super", w["F"], w["df"], c.df, w["p"])
    except ModelError:
        sup = None
    return weak, out, sup


def crosscorr(x, y, M, pre=True):
    """Cross-correlations after an autoregressive filter of x is applied to both (Box and Jenkins 1976), and Haugh's portmanteau tests with both series filtered by their own models."""
    from .diag import ar_fit
    from .tse import lagm
    dx, dy = x - x.mean(), y - y.mean()

    def ar(v):
        P = min(12, len(v) // 8)
        T = [(len(v) * math.log(np.sum(_ls(lags(v, p, 1)[P:], v[P:])[1] ** 2)) + p * math.log(len(v)), p) if p else (len(v) * math.log(np.sum(v[P:] ** 2)), 0) for p in range(P + 1)]
        p = min(T)[1]
        return _ls(lags(v, p, 1)[p:], v[p:])[0] if p else np.zeros(0)
    fl = lambda v, a: v[len(a):] - (lags(v, len(a), 1)[len(a):] @ a if len(a) else 0)

    def cc(a, b):
        n = min(len(a), len(b))
        a, b = a[-n:] - a[-n:].mean(), b[-n:] - b[-n:].mean()
        s = math.sqrt((a @ a) * (b @ b))
        return np.array([(a[:n - j] @ b[j:]) / s if j >= 0 else (a[-j:] @ b[:n + j]) / s for j in range(-M, M + 1)]), n
    ax, ay = ar(dx), ar(dy)
    raw = cc(dx, dy)[0]
    r, n = cc(fl(dx, ax), fl(dy, ax))
    h, n2 = cc(fl(dx, ax), fl(dy, ay))
    j = np.arange(-M, M + 1)
    q = lambda i: float(n2 ** 2 * np.sum(h[i] ** 2 / (n2 - np.abs(j[i]))))
    T = [("x leads y", q(j > 0), int((j > 0).sum())), ("At the same time", q(j == 0), 1), ("y leads x", q(j < 0), int((j < 0).sum())), ("Any relation", q(j > -M - 1), len(j))]
    return dict(j=j, raw=raw, pre=r, both=h, n=n, p=len(ax), tests=[(a, s, d, float(stats.chi2.sf(s, d))) for a, s, d in T])
