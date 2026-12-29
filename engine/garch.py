"""Volatility of one series: the GARCH family with ARMA mean, regressors, volatility in the mean and six distributions, by maximum likelihood; tests, forecasts, value at risk and its evaluation.

References: Engle (1982), Bollerslev (1986), Nelson (1991), Glosten, Jagannathan and Runkle (1993), Zakoian (1994), Ding, Granger and Engle (1993), Engle and Ng (1993), Engle and Lee (1999), Baillie, Bollerslev and Mikkelsen (1996), Fernandez and Steel (1998)."""
import math
import numpy as np
from scipy import optimize, special, stats
from .base import ModelError
from .nbx import jit

MODEL = {"garch": "GARCH", "igarch": "Integrated GARCH", "gjr": "GJR (threshold in the variance)", "tgarch": "TGARCH (threshold in the standard deviation)", "egarch": "EGARCH", "aparch": "Asymmetric power ARCH", "ngarch": "Nonlinear ARCH (free power)", "avgarch": "Absolute value GARCH", "nagarch": "Nonlinear asymmetric GARCH", "csgarch": "Component GARCH", "figarch": "Fractionally integrated GARCH", "hygarch": "Hyperbolic GARCH", "fiaparch": "Fractionally integrated APARCH"}
DIST = {"norm": "Normal", "std": "Student t", "ged": "Generalised error", "snorm": "Skewed normal", "sstd": "Skewed Student t", "sged": "Skewed generalised error", "jsu": "Johnson SU", "nig": "Normal inverse Gaussian"}
ID = {k: i for i, k in enumerate(MODEL)}
DI = {"norm": 0, "std": 1, "ged": 2, "snorm": 3, "sstd": 4, "sged": 5, "jsu": 7, "nig": 8}
ASY = ("gjr", "tgarch", "egarch", "aparch", "nagarch", "fiaparch")
LONG = ("figarch", "hygarch", "fiaparch")                # long memory in the variance
_x, _w = np.polynomial.legendre.leggauss(160)
GX, GW = .5 * (_x + 1), .5 * _w


# ================================================================ distributions with mean 0 and variance 1
@jit
def _ab(d, nu):
    """Constant of the symmetric density and E|z|."""
    if d == 0:
        return -.5 * math.log(2 * math.pi), math.sqrt(2 / math.pi), 0.
    if d == 1:
        return math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - .5 * math.log(math.pi * (nu - 2)), 2 * math.sqrt(nu - 2) / (nu - 1) * math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(.5) - math.lgamma(nu / 2)), 0.
    lam = math.sqrt(2 ** (-2 / nu) * math.exp(math.lgamma(1 / nu) - math.lgamma(3 / nu)))
    return math.log(nu) - math.log(lam) - (1 + 1 / nu) * math.log(2) - math.lgamma(1 / nu), 2 ** (1 / nu) * lam * math.exp(math.lgamma(2 / nu) - math.lgamma(1 / nu)), lam


@jit
def _ld(z, d, c, nu, lam):
    if d == 0:
        return c - .5 * z * z
    if d == 1:
        return c - (nu + 1) / 2 * math.log(1 + z * z / (nu - 2))
    return c - .5 * abs(z / lam) ** nu


@jit
def _skew(d, nu, xi):
    """Constants of the skewed density of Fernandez and Steel."""
    c, m1, lam = _ab(d, nu)
    mu = m1 * (xi - 1 / xi)
    sg = math.sqrt((1 - m1 * m1) * (xi * xi + 1 / (xi * xi)) + 2 * m1 * m1 - 1)
    return c, lam, mu, sg, math.log(2 / (xi + 1 / xi)) + math.log(sg)


@jit
def _jsu(xi, nu):
    """Location and scale of the Johnson SU law with mean 0 and variance 1."""
    r = 1 / nu
    w = math.exp(r * r)
    o = -xi * r
    c = 1 / math.sqrt(.5 * (w - 1) * (w * math.cosh(2 * o) + 1))
    return r, c, c * math.sqrt(w) * math.sinh(o)


@jit
def _nig(xi, nu):
    """alpha, beta, delta, mu of the normal inverse Gaussian law with mean 0 and variance 1; xi: asymmetry between -1 and 1, nu: peakedness."""
    r2 = 1 - xi * xi
    a = math.sqrt(nu) / r2
    b = a * xi
    d = nu / (a * math.sqrt(r2))
    return a, b, d, -b * d * d / nu


@jit
def _k1e(x):
    """exp(x) K1(x), trapezoidal rule on the integral representation."""
    s, h = .5, .16 if x > 30 else .25
    for i in range(1, 400):
        c = math.cosh(i * h)
        u = x * (c - 1)
        if u > 36:
            break
        s += math.exp(-u) * c
    return s * h


@jit
def logpdf(z, dist, xi, nu):
    d = dist % 3
    out = np.empty(len(z))
    if dist == 7:
        r, c, m = _jsu(xi, nu)
        k = -math.log(c * r) - .5 * math.log(2 * math.pi)
        for i in range(len(z)):
            u = (z[i] - m) / c
            v = -xi + math.asinh(u) / r
            out[i] = k - .5 * math.log(u * u + 1) - .5 * v * v
        return out
    if dist == 8:
        a, b, dl, m = _nig(xi, nu)
        k = math.log(a * dl / math.pi) + nu
        for i in range(len(z)):
            u = z[i] - m
            q = math.sqrt(dl * dl + u * u)
            out[i] = k + b * u - a * q + math.log(_k1e(a * q) / q) if q < 1e200 else np.nan
        return out
    if dist < 3:
        c, m1, lam = _ab(d, nu)
        for i in range(len(z)):
            out[i] = _ld(z[i], d, c, nu, lam)
        return out
    c, lam, mu, sg, g = _skew(d, nu, xi)
    for i in range(len(z)):
        a = z[i] * sg + mu
        out[i] = _ld(a / xi if a >= 0 else a * xi, d, c, nu, lam) + g
    return out


@jit
def _moments(dist, xi, nu, gx, gw):
    """E|z|, E[z² ; z < 0]."""
    if dist < 3:
        return _ab(dist, nu)[1], .5
    z = gx / (1 - gx)
    J = gw / (1 - gx) ** 2
    f = np.exp(logpdf(-z, dist, xi, nu))
    return 2 * (J * z * f).sum(), (J * z * z * f).sum()


def draw(rng, size, dist, xi=1., nu=8.):
    k = dist if isinstance(dist, str) else {v: a for a, v in DI.items()}[dist]
    if k == "jsu":
        r, c, m = _jsu(float(xi), float(nu))
        return c * np.sinh(r * (rng.standard_normal(size) + xi)) + m
    if k == "nig":
        a, b, d, m = _nig(float(xi), float(nu))
        v = rng.wald(d * d / nu, d * d, size)
        return m + b * v + np.sqrt(v) * rng.standard_normal(size)
    b = k.lstrip("s") if k.startswith("s") and k != "std" else k
    b = {"norm": "norm", "td": "std", "std": "std", "ged": "ged"}[b]
    if b == "norm":
        z = rng.standard_normal(size)
    elif b == "std":
        z = rng.standard_t(nu, size) * math.sqrt((nu - 2) / nu)
    else:
        g = rng.gamma(1 / nu, 1, size) ** (1 / nu)
        z = g * np.where(rng.random(size) < .5, -1, 1) * math.sqrt(math.exp(math.lgamma(1 / nu) - math.lgamma(3 / nu)))
    if k in ("norm", "std", "ged"):
        return z
    up = rng.random(size) < xi * xi / (1 + xi * xi)
    a = np.where(up, np.abs(z) * xi, -np.abs(z) / xi)
    _, _, mu, sg, _ = _skew(DI[b], nu, xi)
    return (a - mu) / sg


def _cs(b, x, nu):
    if b == "norm":
        return stats.norm.cdf(x)
    if b == "std":
        return stats.t.cdf(x * math.sqrt(nu / (nu - 2)), nu)
    return stats.gennorm.cdf(x * math.sqrt(math.exp(math.lgamma(3 / nu) - math.lgamma(1 / nu))), nu)


def _qs(b, p, nu):
    if b == "norm":
        return stats.norm.ppf(p)
    if b == "std":
        return stats.t.ppf(p, nu) * math.sqrt((nu - 2) / nu)
    return stats.gennorm.ppf(p, nu) / math.sqrt(math.exp(math.lgamma(3 / nu) - math.lgamma(1 / nu)))


def _base(k):
    return k if k in ("norm", "std", "ged", "jsu", "nig") else {"snorm": "norm", "sstd": "std", "sged": "ged"}[k]


def _nigtab(xi, nu):
    """Distribution function of the normal inverse Gaussian law on a grid."""
    x = np.sinh(np.linspace(-6., 6., 6001)) / math.sinh(6.) * 60
    f = np.exp(logpdf(x, 8, float(xi), float(nu)))
    F = np.r_[0., np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(x))]
    return x, F / F[-1]


def cdf(x, k, xi=1., nu=8.):
    if k == "jsu":
        r, c, m = _jsu(float(xi), float(nu))
        return stats.norm.cdf(-xi + np.arcsinh((np.asarray(x, float) - m) / c) / r)
    if k == "nig":
        return np.interp(x, *_nigtab(xi, nu))
    b, x = _base(k), np.asarray(x, float)
    if b == k:
        return _cs(b, x, nu)
    _, _, mu, sg, _ = _skew(DI[b], nu, xi)
    a = x * sg + mu
    g = 2 / (xi + 1 / xi)
    return np.where(a < 0, g / xi * _cs(b, np.minimum(a, 0) * xi, nu), 1 - g * xi * _cs(b, -np.maximum(a, 0) / xi, nu))


def ppf(p, k, xi=1., nu=8.):
    if k == "jsu":
        r, c, m = _jsu(float(xi), float(nu))
        return c * np.sinh(r * (stats.norm.ppf(np.asarray(p, float)) + xi)) + m
    if k == "nig":
        x, F = _nigtab(xi, nu)
        i = np.r_[True, np.diff(F) > 1e-15]
        return np.interp(p, F[i], x[i])
    b, p = _base(k), np.asarray(p, float)
    if b == k:
        return _qs(b, p, nu)
    _, _, mu, sg, _ = _skew(DI[b], nu, xi)
    g = 2 / (xi + 1 / xi)
    lo = g / xi * .5
    a = np.where(p < lo, _qs(b, np.minimum(p / (g / xi), .5), nu) / xi, -_qs(b, np.clip((1 - p) / (g * xi), 1e-300, .5), nu) * xi)
    return (a - mu) / sg


def tail(p, k, xi=1., nu=8.):
    """Mean of z below its quantile p."""
    q = p * GX
    return float((GW * ppf(q, k, xi, nu)).sum())


# ================================================================ recursion
@jit
def _figw(phi, d, beta, n):
    """Weights of the fractional model on past squares."""
    dl, lam = np.empty(n), np.empty(n)
    dl[0], lam[0] = d, d + phi - beta
    for i in range(1, n):
        dl[i] = (i - d) / (i + 1) * dl[i - 1]
        lam[i] = beta * lam[i - 1] + dl[i] - phi * dl[i - 1]
    return lam


@jit
def _lamw(mod, phi, d, beta, k, n):
    """The same for the hyperbolic model: a mixture with the weights of a GARCH(1,1)."""
    lam = _figw(phi, d, beta, n)
    if mod == 11:
        g = phi - beta
        for i in range(n):
            lam[i] = k * lam[i] + (1 - k) * g
            g *= beta
    return lam


@jit
def filt(th, S, y, X, V, h0, gx, gw):
    """S: model, dist, const, ar, ma, archm, nx, arch, garch, nv, target. Returns log likelihood by period, residuals, variances, long component."""
    mod, dist, cn, ar, ma, am, nx, p, q, nv, tg, tr = S
    n = len(y)
    j = 0
    mu = th[0] if cn else 0.
    j += cn
    A, M = th[j:j + ar], th[j + ar:j + ar + ma]
    j += ar + ma
    lm = th[j] if am else 0.
    j += 1 if am else 0
    bx = th[j:j + nx]
    j += nx
    w = 0. if tg else th[j]
    j += 0 if tg else 1
    a = th[j:j + p]
    j += p
    if mod == 1:
        b = np.empty(q)
        b[:q - 1] = th[j:j + q - 1]
        b[q - 1] = 1 - a.sum() - b[:q - 1].sum()
        j += q - 1
    else:
        b = th[j:j + q]
        j += q
    g = np.zeros(p)
    if mod in (2, 3, 4, 5, 8, 12):
        g = th[j:j + p]
        j += p
    dl = 1. if mod in (3, 7) else 2.
    if mod in (5, 6, 12):
        dl = th[j]
        j += 1
    r1 = r2 = 0.
    if mod == 9:
        r1, r2 = th[j], th[j + 1]
        j += 2
    fd, kh = 0., 1.
    if mod >= 10:
        fd = th[j]
        j += 1
    if mod == 11:
        kh = th[j]
        j += 1
    vx = th[j:j + nv]
    j += nv
    xi = 1.
    nu = 8.
    if dist >= 3:
        xi = th[j]
        j += 1
    if dist % 3:
        nu = th[j]
    ez, kn = _moments(dist, xi, nu, gx, gw)
    e, h, Q, m0 = np.zeros(n), np.zeros(n), np.zeros(n), np.empty(n)
    for t in range(n):
        s = mu
        for k in range(nx):
            s += X[t, k] * bx[k]
        m0[t] = s
    if h0 <= 0:                                          # start: mean of the squared residuals without the recursion
        s = 0.
        for t in range(n):
            r = y[t] - m0[t]
            if tr or t >= max(ar, ma):
                for k in range(min(ar, t)):
                    r -= A[k] * (y[t - k - 1] - m0[t - k - 1])
                for k in range(min(ma, t)):
                    r -= M[k] * e[t - k - 1]
            e[t] = r
            s += abs(r) ** dl if dl != 2. else r * r
        h0 = (s / n) ** (2 / dl)
    if tg:
        pe = a.sum() + b.sum()
        if mod == 2:
            pe += kn * g.sum()
        w = h0 * (1 - pe)
        for k in range(nv):
            w -= vx[k] * V[:, k].mean()
    f0 = h0
    if mod == 12:                                        # start of the powered shocks
        f0 = 0.
        for t in range(n):
            f0 += (abs(e[t]) - (g[0] if p else 0.) * e[t]) ** dl if e[t] != 0 else h0 ** (dl / 2)
        f0 /= n
    if mod >= 10:
        lam = _lamw(mod, a[0] if p else 0., fd, b[0] if q else 0., kh, n + 1000)
        cl = np.zeros(len(lam) + 1)
        for k in range(len(lam)):
            cl[k + 1] = cl[k] + lam[k]
        w = w / (1 - (b[0] if q else 0.))
    P = max(p, q)
    pw = np.empty(n)                                     # power of the standard deviation used by the model
    H0 = h0 ** (dl / 2)
    for t in range(n):
        add = 0.
        for k in range(nv):
            add += vx[k] * V[t, k]
        if mod >= 10:
            s = w + add + f0 * (cl[1000] - cl[t] if t < 1000 else 0.)
            if mod == 12:
                for k in range(min(t, 1000)):
                    s += lam[k] * pw[t - 1 - k]
                h[t] = max(s, 1e-300) ** (2 / dl)
            else:
                for k in range(min(t, 1000)):
                    s += lam[k] * e[t - 1 - k] ** 2
                h[t] = s
        elif t < P:
            h[t] = h0
            pw[t] = math.log(h0) if mod == 4 else H0
            Q[t] = h0
        elif mod == 4:
            s = w + add
            for k in range(p):
                z = e[t - 1 - k] / math.sqrt(h[t - 1 - k])
                s += a[k] * z + g[k] * (abs(z) - ez)
            for k in range(q):
                s += b[k] * pw[t - 1 - k]
            s = min(max(s, -300.), 300.)
            pw[t] = s
            h[t] = math.exp(s)
        elif mod == 9:
            Q[t] = w + add + r1 * Q[t - 1] + r2 * (e[t - 1] ** 2 - h[t - 1])
            s = Q[t]
            for k in range(p):
                s += a[k] * (e[t - 1 - k] ** 2 - Q[t - 1 - k])
            for k in range(q):
                s += b[k] * (h[t - 1 - k] - Q[t - 1 - k])
            h[t] = s
        else:
            s = w + add
            for k in range(p):
                u = e[t - 1 - k]
                if mod in (0, 1):
                    s += a[k] * u * u
                elif mod == 2:
                    s += (a[k] + (g[k] if u < 0 else 0.)) * u * u
                elif mod == 8:
                    s += a[k] * (u - g[k] * math.sqrt(h[t - 1 - k])) ** 2
                else:
                    s += a[k] * max(abs(u) - g[k] * u, 0.) ** dl
            for k in range(q):
                s += b[k] * pw[t - 1 - k]
            pw[t] = s
            h[t] = s if dl == 2. else max(s, 1e-300) ** (2 / dl)
        if not h[t] > 1e-300 or not h[t] < 1e300:
            h[t] = np.nan
            return np.full(n, np.nan), e, h, Q
        r = y[t] - m0[t]
        c = lm * (math.sqrt(h[t]) if am == 1 else h[t]) if am else 0.
        r -= c
        if tr or t >= max(ar, ma):
            for k in range(min(ar, t)):
                v = lm * (math.sqrt(h[t - k - 1]) if am == 1 else h[t - k - 1]) if am else 0.
                r -= A[k] * (y[t - k - 1] - m0[t - k - 1] - v)
            for k in range(min(ma, t)):
                r -= M[k] * e[t - k - 1]
        e[t] = r
        if mod == 12:
            pw[t] = max(abs(r) - (g[0] if p else 0.) * r, 1e-300) ** dl
    return logpdf(e / np.sqrt(h), dist, xi, nu) - .5 * np.log(h), e, h, Q


class Garch:
    """One model on one series. fit() gives the estimates."""

    def __init__(s, y, model="garch", dist="norm", p=1, q=1, ar=0, ma=0, const=True, archm=0, X=None, V=None, target=False, stationary=True, xn=(), vn=()):
        s.y = np.asarray(y, float)
        s.n = len(s.y)
        s.kws = dict(model=model, dist=dist, p=p, q=q, ar=ar, ma=ma, const=const, archm=archm, X=X, V=V, target=target, stationary=stationary, xn=xn, vn=vn)
        s.X = np.zeros((s.n, 0)) if X is None else np.asarray(X, float)
        s.V = np.zeros((s.n, 0)) if V is None else np.asarray(V, float)
        s.model, s.dist, s.p, s.q, s.ar, s.ma, s.am = model, dist, p, q, ar, ma, archm
        if model == "igarch" and p + q < 2 or model == "igarch" and q < 1:
            raise ModelError("The integrated model needs at least one ARCH and one GARCH term.")
        if model in LONG and (p > 1 or q > 1):
            raise ModelError("The fractionally integrated model allows at most one ARCH and one GARCH term.")
        if model == "csgarch" and p < 1:
            raise ModelError("The component model needs an ARCH term.")
        target = target and model in ("garch", "gjr")
        s.stat = stationary or target
        s.S = (ID[model], DI[dist], int(const), ar, ma, archm, s.X.shape[1], p, q, s.V.shape[1], int(target), 0)
        N, lo, hi = [], [], []

        def add(n, a, b):
            N.append(n)
            lo.append(a)
            hi.append(b)
        sd = s.y.std()
        if not sd > 0:
            raise ModelError("The series does not vary.")
        s.sd = sd
        if const:
            add("Mean", -np.inf, np.inf)
        s._arma(add)
        if archm:
            add("Volatility in the mean", -np.inf, np.inf)
        for k in range(s.X.shape[1]):
            add((list(xn) + [f"x{k + 1}"] * 99)[k], -np.inf, np.inf)
        s.iw = len(N)
        if not target:
            add("ω", -np.inf if model == "egarch" else 1e-12, np.inf)
        eg, one = model == "egarch", model in LONG
        s.ia = len(N)
        for k in range(p):
            add("φ" if one else f"α{k + 1}", -np.inf if eg else 0., np.inf if eg else .5 if one else .9999)
        for k in range(q - (model == "igarch")):
            add("β" if one else f"β{k + 1}", -.9999 if eg else 0., .9999)
        if model in ASY:
            for k in range(p):
                add(f"γ{k + 1}", *{"gjr": (-1., 2.), "egarch": (-np.inf, np.inf), "nagarch": (-10., 10.)}.get(model, (-.9999, .9999)))
        if model in ("aparch", "ngarch", "fiaparch"):
            add("δ", .1, 6.)
        if model == "csgarch":
            add("ρ", .5, .99999)
            add("φ", 0., .9999)
        if one:
            add("d of the variance", .001, .9999)
        if model == "hygarch":
            add("κ", 0., 1. if stationary else 1.5)
        s.iv = len(N)
        for k in range(s.V.shape[1]):
            add((list(vn) + [f"v{k + 1}"] * 99)[k] + " in the variance", -np.inf if eg else 0., np.inf)
        s.id = len(N)
        if DI[dist] >= 3:
            add("Skewness", *{"jsu": (-20., 20.), "nig": (-.99, .99)}.get(dist, (.1, 10.)))
        if _base(dist) == "std":
            add("Degrees of freedom", 2.05, 200.)
        if _base(dist) == "ged":
            add("Shape", .2, 20.)
        if dist in ("jsu", "nig"):
            add("Shape", *{"jsu": (.3, 30.), "nig": (.02, 200.)}[dist])
        s.names, s.lo, s.hi = N, np.array(lo), np.array(hi)
        s.k = len(N)
        if s.n < s.k + 10:
            raise ModelError(f"The model has {s.k} parameters and the series only {s.n} periods.")

    # ------------------------------------------------------------ pieces
    def _arma(s, add):
        for k in range(s.ar):
            add(f"AR({k + 1})", -.999 if s.ar == 1 else -np.inf, .999 if s.ar == 1 else np.inf)
        for k in range(s.ma):
            add(f"MA({k + 1})", -.999 if s.ma == 1 else -np.inf, .999 if s.ma == 1 else np.inf)

    def run(s, th, y=None, X=None, V=None, h0=0.):
        return filt(np.asarray(th, float), s.S, s.y if y is None else y, s.X if X is None else X, s.V if V is None else V, float(h0), GX, GW)

    def tailpar(s, th):
        t = list(th[s.id:])
        xi = t.pop(0) if DI[s.dist] >= 3 else 1.
        return xi, (t[0] if t else 8.)

    def parts(s, th):
        a = th[s.ia:s.ia + s.p]
        j = s.ia + s.p
        nb = s.q - (s.model == "igarch")
        b = th[j:j + nb]
        j += nb
        if s.model == "igarch":
            b = np.r_[b, 1 - a.sum() - b.sum()]
        g = th[j:j + s.p] if s.model in ASY else np.zeros(s.p)
        j += s.p if s.model in ASY else 0
        return a, b, g, th[j:s.iv]

    def persistence(s, th):
        a, b, g, r = s.parts(np.asarray(th, float))
        m = s.model
        if m in ("igarch", "figarch", "fiaparch"):
            return 1.
        if m == "hygarch":
            f, be, k = (a[0] if s.p else 0.), (b[0] if s.q else 0.), r[1]
            return float(k + (1 - k) * (f - be) / (1 - be))
        if m == "egarch":
            return float(b.sum())
        if m == "csgarch":
            return float(r[0])
        xi, nu = s.tailpar(th)
        ez, kn = _moments(DI[s.dist], xi, nu, GX, GW)
        if m == "garch":
            return float(a.sum() + b.sum())
        if m == "gjr":
            return float(a.sum() + b.sum() + kn * g.sum())
        if m == "nagarch":
            return float(b.sum() + (a * (1 + g ** 2)).sum())
        d = {"tgarch": 1., "avgarch": 1.}.get(m) or r[0]
        z, D = GX / (1 - GX), DI[s.dist]
        J = GW / (1 - GX) ** 2
        up, dn = (J * z ** d * np.exp(logpdf(z, D, xi, nu))).sum(), (J * z ** d * np.exp(logpdf(-z, D, xi, nu))).sum()
        return float(b.sum() + sum(x * ((1 - c) ** d * up + (1 + c) ** d * dn) for x, c in zip(a, g)))

    def uncond(s, th, h=None):
        """Long-run variance, where it exists."""
        pe = s.persistence(th)
        if s.S[10]:
            return float(np.mean(s.run(th)[1] ** 2))
        w = th[s.iw] + float(s.V.mean(0) @ th[s.iv:s.id]) if s.V.shape[1] else th[s.iw]
        if pe >= 1 or s.model in ("igarch", "figarch", "fiaparch"):
            return np.nan
        if s.model == "hygarch":
            w = w / (1 - (s.parts(th)[1][0] if s.q else 0.))
        if s.model == "egarch":
            return float(math.exp(min(w / (1 - pe), 300)))
        v = w / (1 - pe)
        d = {"tgarch": 1., "avgarch": 1.}.get(s.model, 2.)
        if s.model in ("aparch", "ngarch", "fiaparch"):
            d = s.parts(th)[3][0]
        return float(max(v, 0) ** (2 / d))

    def _m0(s, ys):
        """Least squares for the mean: its coefficients and the residual variance."""
        yy = ys
        Z = np.column_stack([np.ones(s.n)] * s.S[2] + [s.X]) if s.S[2] or s.X.shape[1] else np.zeros((s.n, 0))
        b = np.linalg.lstsq(Z, yy, rcond=None)[0] if Z.shape[1] else np.zeros(0)
        r = yy - Z @ b
        ar = np.zeros(s.ar)
        if s.ar:
            L = np.column_stack([np.r_[np.zeros(k), r[:-k]] for k in range(1, s.ar + 1)])
            ar = np.clip(np.linalg.lstsq(L, r, rcond=None)[0], -.9, .9)
            r = r - L @ ar
        return list(b[:s.S[2]]) + list(ar) + [.05 * (-1) ** k for k in range(s.ma)] + ([0.] if s.am else []) + list(b[s.S[2]:]), r.var()

    def start(s, ys):
        """Starting values: least squares for the mean, a grid for the variance."""
        m, v = s._m0(ys)
        out = []
        M = s.model
        G = [(.05, .9), (.1, .8), (.2, .6), (.05, .5), (.03, .96)]
        for a, b_ in G:
            if not s.q:
                b_ = 0.
            al, be = [a / max(s.p, 1)] * s.p, [b_ / max(s.q, 1)] * s.q
            for g in ((0.,) if M not in ASY else (.05, -.05) if M == "gjr" else (.1, -.1) if M == "egarch" else (.3, -.3)):
                t = list(m)
                if M == "egarch":
                    be = [min(.97, b_ + .05) / max(s.q, 1)] * s.q if s.q else []
                    t += [math.log(v) * (1 - sum(be))] + [g] * s.p + be + [2 * a] * s.p
                    e = []
                else:
                    pe = min(a + b_ + (.5 * g if M == "gjr" else a * g * g if M == "nagarch" else 0), .98)
                    d = 1. if M in ("tgarch", "avgarch") else 1.5 if M in ("aparch", "ngarch", "fiaparch") else 2.
                    w = v ** (d / 2) * (1 - pe) * (.8 if d < 2 else 1)
                    if M == "igarch":
                        be = be[:-1]
                        w = v * .02
                    if M in LONG:
                        al, be = [.2] * s.p, [b_ * .5] * s.q
                        w = v ** (d / 2) * .1
                    if M == "csgarch":
                        w = v * .01
                    t += ([] if s.S[10] else [w]) + al + be + ([g] * s.p if M in ASY else [])
                    e = [d] if M in ("aparch", "ngarch") else [.99, .04] if M == "csgarch" else [.4] if M == "figarch" else [.5, .9] if M == "hygarch" else [1.5, .4] if M == "fiaparch" else []
                t += e + [0. if M == "egarch" else 1e-4] * s.V.shape[1]
                t += ([1.] if 3 <= DI[s.dist] < 6 else [0.] if DI[s.dist] > 6 else []) + ({"std": [7.], "ged": [1.5], "jsu": [2.], "nig": [2.]}.get(_base(s.dist), []))
                out.append(np.array(t))
        return out

    def fit(s, starts=3, start=None):
        """Maximum likelihood on the series divided by its standard deviation, then in the original units."""
        c = s.sd
        ys = s.y / c
        Vs = s.V / np.where(s.V.std(0) > 0, s.V.std(0), 1)
        vs = np.where(s.V.std(0) > 0, s.V.std(0), 1)
        Xs, xs = s.X / np.where(s.X.std(0) > 0, s.X.std(0), 1), np.where(s.X.std(0) > 0, s.X.std(0), 1)
        lo, hi = s.lo.copy(), s.hi.copy()

        def nll(t):
            with np.errstate(all="ignore"):
                l = s.run(t, ys, Xs, Vs)[0]
            v = -l.mean()
            return v if np.isfinite(v) else 1e6

        def grad(t):
            g = np.empty(len(t))
            for i in range(len(t)):
                e = 6e-6 * max(abs(t[i]), .1)
                a, b = t.copy(), t.copy()
                a[i], b[i] = min(t[i] + e, hi[i]), max(t[i] - e, lo[i])
                g[i] = (nll(a) - nll(b)) / (a[i] - b[i])
            return g
        lim = .9995
        con = [] if s.model in ("igarch", "csgarch", "egarch") + LONG or not s.stat else [dict(type="ineq", fun=lambda t: lim - s.persistence(t))]
        if s.model == "csgarch":
            con = [dict(type="ineq", fun=lambda t: t[s.iv - 2] - .0001 - s.parts(t)[0].sum() - s.parts(t)[1].sum()), dict(type="ineq", fun=lambda t: s.parts(t)[1].sum() - t[s.iv - 1])]
        if s.model == "igarch":
            con = [dict(type="ineq", fun=lambda t: s.parts(t)[1][-1])]
        if s.model in LONG:
            jd = s.iv - 1 - (s.model == "hygarch")
            con = [dict(type="ineq", fun=lambda t: t[jd] + (t[s.ia] if s.p else 0) - (t[s.ia + s.p] if s.q else 0))]
        sc = np.r_[np.ones(s.iw)]
        S0 = s.start(ys)
        if start is not None:
            q = np.asarray(start, float)
            S0 = [s._scale(q, c, xs, vs, -1)] + S0[:2]
            starts = 1
        S0 = sorted((np.clip(t, np.where(np.isfinite(lo), lo + 1e-9, -1e9), np.where(np.isfinite(hi), hi - 1e-9, 1e9)) for t in S0), key=nll) if start is None else S0
        best = None
        bd = list(zip([None if not np.isfinite(a) else a for a in lo], [None if not np.isfinite(a) else a for a in hi]))
        for t in S0[:starts]:
            try:
                r = optimize.minimize(nll, t, jac=grad, method="SLSQP", bounds=bd, constraints=con, options=dict(maxiter=400, ftol=1e-11))
            except (ValueError, np.linalg.LinAlgError):
                continue
            if np.isfinite(r.fun) and r.fun < 1e5 and (best is None or r.fun < best.fun - 1e-9):
                best = r
        if best is None:
            raise ModelError("The likelihood could not be maximised. Try a simpler model.")
        ok = all(q["fun"](best.x) > -1e-7 for q in con)
        r = optimize.minimize(nll, best.x, jac=grad, method="SLSQP", bounds=bd, constraints=con, options=dict(maxiter=200, ftol=1e-13))
        if r.fun <= best.fun:
            best = r
        s.conv = bool(ok and np.isfinite(best.fun))
        s.b = s._scale(best.x, c, xs, vs, 1)
        s.done()
        return s

    def _scale(s, t, c, xs, vs, w):
        """Between the units of the data (w = 1) and the standardized series (w = -1)."""
        t = np.array(t, float)
        k = c ** w
        j = s.S[2]
        t[:j] *= k
        j += s.ar + s.ma
        if s.am:
            t[j] *= 1. if s.am == 1 else 1 / k
            j += 1
        nx = s.X.shape[1]
        t[j:j + nx] *= k / xs ** w
        nv = s.V.shape[1]
        if s.model == "egarch":
            b = s.parts(t)[1].sum()
            t[s.iw] += w * 2 * math.log(c) * (1 - b)
            t[s.iv:s.id] /= vs ** w
        else:
            d = {"tgarch": 1., "avgarch": 1.}.get(s.model, 2.)
            if s.model in ("aparch", "ngarch", "fiaparch"):
                d = s.parts(t)[3][0]
            if not s.S[10]:
                t[s.iw] *= k ** d
            t[s.iv:s.id] *= k ** d / vs ** w
        return t

    def done(s):
        """Quantities at the estimates, usual and robust standard errors."""
        s.l, s.e, s.h, s.Q = s.run(s.b)
        s.ll = float(s.l.sum())
        s.z = s.e / np.sqrt(s.h)
        k, n = s.k, s.n
        st = 1e-4 * np.maximum(np.abs(s.b), 1e-2)
        for i in range(s.S[2]):
            st[i] = 1e-4 * s.sd
        if not s.S[10]:
            st[s.iw] = 1e-3 * abs(s.b[s.iw]) if s.model != "egarch" else 1e-4 * max(abs(s.b[s.iw]), .1)
        for j in range(s.S[2] + s.ar + s.ma + (1 if s.am else 0), s.iw):
            st[j] = 1e-4 * s.sd / max(s.X[:, j - s.iw].std(), 1e-12)
        nv = s.V.shape[1]
        for j in range(nv):
            sdv = max(s.V[:, j].std(), 1e-12)
            st[s.iv + j] = 1e-3 * (1 if s.model == "egarch" else np.sqrt(np.median(s.h)) ** ({"tgarch": 1., "avgarch": 1.}.get(s.model, 2.))) / sdv
        sgn = np.where(s.b + st > s.hi, -1., 1.)
        at = (s.b - s.lo < 1.5 * st) | (s.hi - s.b < 1.5 * st)
        s.edge = [s.names[i] for i in range(k) if at[i]]
        fr = np.flatnonzero(~at)
        f = lambda t: s.run(t)[0]
        U, s.De, s.Dh = np.zeros((n, k)), np.zeros((n, k)), np.zeros((n, k))     # scores, derivatives of the residuals and of log variances
        for i in fr:
            a, b = s.b.copy(), s.b.copy()
            a[i] += st[i]
            b[i] -= st[i]
            u, v = s.run(a), s.run(b)
            U[:, i], s.De[:, i], s.Dh[:, i] = (u[0] - v[0]) / (2 * st[i]), (u[1] - v[1]) / (2 * st[i]), np.log(np.maximum(u[2], 1e-300) / np.maximum(v[2], 1e-300)) / (2 * st[i])
        s.U = U
        g = lambda t: float(f(t).sum())
        m = len(fr)
        H = np.zeros((m, m))
        for a in range(m):
            for b in range(a, m):
                i, j = fr[a], fr[b]
                q = []
                for u, v in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                    t = s.b.copy()
                    t[i] += u * st[i]
                    t[j] += v * st[j]
                    q.append(g(t))
                H[a, b] = H[b, a] = (q[0] - q[1] - q[2] + q[3]) / (4 * st[i] * st[j])
        s.V1, s.V2 = np.full((k, k), np.nan), np.full((k, k), np.nan)
        try:
            P = np.linalg.inv(-H)
            s.V1[np.ix_(fr, fr)] = P
            s.V2[np.ix_(fr, fr)] = P @ (U[:, fr].T @ U[:, fr]) @ P
        except np.linalg.LinAlgError:
            pass
        with np.errstate(all="ignore"):
            s.se, s.rse = np.sqrt(np.diag(s.V1)), np.sqrt(np.diag(s.V2))
        s.pe = s.persistence(s.b)
        s.uv = s.uncond(s.b)

    def simulate(s, Z):
        """One sample of the length of the data from standardized errors Z."""
        return _sim(s.b, s.S, s.y, s.e, s.h, s.Q, Z[None], s.X, s.V, s.X, s.V, float(np.mean(s.e ** 2)), GX, GW)[0][0]

    def refit(s, y):
        return Garch(y, **s.kws).fit(1, s.b)

    def fade(s, v, H=60, B=2000, seed=1):
        """Expected variance after a standardized shock v today, less the expected variance without knowing the shock, from simulated paths with the same later errors."""
        rng = np.random.default_rng(seed)
        xi, nu = s.tailpar(s.b)
        Z = draw(rng, (B, H + 1), s.dist, xi, nu)
        a = s._hpaths(Z).mean(0)[1:]
        Z = Z.copy()
        Z[:, 0] = v
        return s._hpaths(Z).mean(0)[1:] - a

    def _hpaths(s, Z):
        H = Z.shape[1]
        return _sim(s.b, s.S, s.y, s.e, s.h, s.Q, Z, s.X, s.V, np.repeat(s.X[-1:], H, 0), np.repeat(s.V[-1:], H, 0), float(np.mean(s.e ** 2)), GX, GW)[1]

    def clone(s, starts=2, **new):
        """Another specification for the same series."""
        return Garch(s.y, **dict(s.kws, **new)).fit(starts)

    def ic(s):
        k, n, l = s.k, s.n, -2 * s.ll
        return {"AIC": l + 2 * k, "BIC": l + k * math.log(n), "HQ": l + 2 * k * math.log(math.log(n)), "AICc": l + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)}

    def news(s, x, h=None):
        """Variance next period after a shock x, starting from the long-run variance or from the variance h."""
        v = s.uv if np.isfinite(s.uv) else float(np.mean(s.h))
        th = s.b.copy()
        a, b, g, r = s.parts(th)
        m = s.model
        w = th[s.iw] if not s.S[10] else v * (1 - s.pe)
        if s.V.shape[1]:
            w += float(s.V.mean(0) @ th[s.iv:s.id])
        a, b, g = (a[0] if s.p else 0.), b.sum(), (g[0] if s.p else 0.)
        v = v if h is None else h
        if m == "egarch":
            z = x / math.sqrt(v)
            xi, nu = s.tailpar(th)
            return np.exp(w + b * math.log(v) + a * z + g * (np.abs(z) - _moments(DI[s.dist], xi, nu, GX, GW)[0]))
        if m in ("garch", "igarch"):
            return w + b * v + a * x ** 2
        if m == "gjr":
            return w + b * v + (a + g * (x < 0)) * x ** 2
        if m == "nagarch":
            return w + b * v + a * (x - g * math.sqrt(v)) ** 2
        if m == "csgarch":
            return v + (a + r[1]) * (x ** 2 - v)
        if m in ("figarch", "hygarch"):
            return np.maximum(v + _lamw(ID[m], float(a), float(r[0]), float(b), float(r[1]) if m == "hygarch" else 1., 1)[0] * (x ** 2 - v), 0)
        if m == "fiaparch":
            d = r[0]
            ref = float(np.mean((np.abs(s.e) - g * s.e) ** d))
            return np.maximum(v ** (d / 2) + _figw(float(a), float(r[1]), float(b), 1)[0] * ((np.abs(x) - g * x) ** d - ref), 0) ** (2 / d)
        d = 1. if m in ("tgarch", "avgarch") else r[0]
        return (w + b * v ** (d / 2) + a * (np.abs(x) - g * x) ** d) ** (2 / d)

    def forecast(s, H, B=4000, seed=1, Xf=None, Vf=None):
        """Simulated paths of the series and its variance: mean and variance forecasts, quantiles."""
        rng = np.random.default_rng(seed)
        xi, nu = s.tailpar(s.b)
        Z = draw(rng, (B, H), s.dist, xi, nu)
        Z = np.vstack([Z[:B // 2], -Z[:B // 2]]) if s.dist in ("norm", "std", "ged") else Z
        Xf = np.repeat(s.X[-1:], H, 0) if Xf is None else Xf
        Vf = np.repeat(s.V[-1:], H, 0) if Vf is None else Vf
        Y, HH = _sim(s.b, s.S, s.y, s.e, s.h, s.Q, Z, s.X, s.V, Xf, Vf, float(np.mean(s.e ** 2)), GX, GW)
        return Y, HH


@jit
def _sim(th, S, y, e, h, Q, Z, X, V, Xf, Vf, h0, gx, gw):
    """Paths after the sample, each step computed with the recursion of the model."""
    mod, dist, cn, ar, ma, am, nx, p, q, nv, tg, tr = S
    B, H = Z.shape
    n = len(y)
    j = 0
    mu = th[0] if cn else 0.
    j += cn
    A, M = th[j:j + ar], th[j + ar:j + ar + ma]
    j += ar + ma
    lm = th[j] if am else 0.
    j += 1 if am else 0
    bx = th[j:j + nx]
    j += nx
    w = 0. if tg else th[j]
    j += 0 if tg else 1
    a = th[j:j + p]
    j += p
    if mod == 1:
        b = np.empty(q)
        b[:q - 1] = th[j:j + q - 1]
        b[q - 1] = 1 - a.sum() - b[:q - 1].sum()
        j += q - 1
    else:
        b = th[j:j + q]
        j += q
    g = np.zeros(p)
    if mod in (2, 3, 4, 5, 8, 12):
        g = th[j:j + p]
        j += p
    dl = 1. if mod in (3, 7) else 2.
    if mod in (5, 6, 12):
        dl = th[j]
        j += 1
    r1 = r2 = fd = 0.
    kh = 1.
    if mod == 9:
        r1, r2 = th[j], th[j + 1]
        j += 2
    if mod >= 10:
        fd = th[j]
        j += 1
    if mod == 11:
        kh = th[j]
        j += 1
    vx = th[j:j + nv]
    j += nv
    xi, nu = 1., 8.
    if dist >= 3:
        xi = th[j]
        j += 1
    if dist % 3:
        nu = th[j]
    ez, kn = _moments(dist, xi, nu, gx, gw)
    if tg:
        w = h0 * (1 - a.sum() - b.sum() - (kn * g.sum() if mod == 2 else 0.))
        for k in range(nv):
            w -= vx[k] * V[:, k].mean()
    K = max(p, q, ar, ma, 1)
    if mod >= 10:
        K = max(min(n, 1000), K)
        lam = _lamw(mod, a[0] if p else 0., fd, b[0] if q else 0., kh, 1000 + H)
        w = w / (1 - (b[0] if q else 0.))
        f0 = h0
        if mod == 12:
            f0 = 0.
            for t in range(n):
                f0 += (abs(e[t]) - (g[0] if p else 0.) * e[t]) ** dl
            f0 /= n
        rest = f0 * lam[min(n, 1000):1000].sum() if n < 1000 else 0.
    Y, HH = np.empty((B, H)), np.empty((B, H))
    E, G, D, U = np.empty(K + H), np.empty(K + H), np.empty(K + H), np.empty(K + H)
    for i in range(B):
        for k in range(K):
            t = n - K + k
            E[k], G[k], D[k] = e[t], h[t], Q[t]
            s = mu
            for c in range(nx):
                s += X[t, c] * bx[c]
            if am:
                s += lm * (math.sqrt(h[t]) if am == 1 else h[t])
            U[k] = y[t] - s
        for f in range(H):
            t = K + f
            s = w
            for k in range(nv):
                s += vx[k] * Vf[f, k]
            if mod >= 10:
                s += rest
                for k in range(min(t, 1000)):
                    u = E[t - 1 - k]
                    s += lam[k] * (u * u if mod < 12 else max(abs(u) - (g[0] if p else 0.) * u, 0.) ** dl)
                v = s if mod < 12 else max(s, 1e-300) ** (2 / dl)
            elif mod == 4:
                for k in range(p):
                    z = E[t - 1 - k] / math.sqrt(G[t - 1 - k])
                    s += a[k] * z + g[k] * (abs(z) - ez)
                for k in range(q):
                    s += b[k] * math.log(G[t - 1 - k])
                v = math.exp(min(max(s, -300.), 300.))
            elif mod == 9:
                D[t] = s + r1 * D[t - 1] + r2 * (E[t - 1] ** 2 - G[t - 1])
                v = D[t]
                for k in range(p):
                    v += a[k] * (E[t - 1 - k] ** 2 - D[t - 1 - k])
                for k in range(q):
                    v += b[k] * (G[t - 1 - k] - D[t - 1 - k])
            else:
                for k in range(p):
                    u = E[t - 1 - k]
                    if mod in (0, 1):
                        s += a[k] * u * u
                    elif mod == 2:
                        s += (a[k] + (g[k] if u < 0 else 0.)) * u * u
                    elif mod == 8:
                        s += a[k] * (u - g[k] * math.sqrt(G[t - 1 - k])) ** 2
                    else:
                        s += a[k] * max(abs(u) - g[k] * u, 0.) ** dl
                for k in range(q):
                    s += b[k] * G[t - 1 - k] ** (dl / 2)
                v = s if dl == 2. else max(s, 1e-300) ** (2 / dl)
            v = max(v, 1e-300)
            G[t] = v
            E[t] = Z[i, f] * math.sqrt(v)
            r = E[t]
            for k in range(ar):
                r += A[k] * U[t - 1 - k]
            for k in range(ma):
                r += M[k] * E[t - 1 - k]
            U[t] = r
            s = mu + r
            for c in range(nx):
                s += Xf[f, c] * bx[c]
            if am:
                s += lm * (math.sqrt(v) if am == 1 else v)
            Y[i, f], HH[i, f] = s, v
    return Y, HH


# ================================================================ tests
def _acf2(x, L):
    u = x - x.mean()
    return np.array([u[k:] @ u[:-k] for k in range(1, L + 1)]) / (u @ u)


def box(x, L, df=0):
    """Ljung-Box, and the weighted form of Fisher and Gallagher (2012)."""
    n = len(x)
    r = _acf2(x, L) ** 2 / (n - np.arange(1, L + 1))
    a = n * (n + 2) * r.sum()
    w = n * (n + 2) * (np.arange(L, 0, -1) / L * r).sum()
    v = 2 * L * L + 3 * L + 1 - 6 * L * df
    pw = stats.gamma.sf(w, .75 * (L + 1) ** 2 * L / v, scale=2 / 3 * v / (L * (L + 1))) if v > 0 else np.nan
    return a, (special.chdtrc(L - df, a) if L > df else np.nan), w, pw


def archlm(x, L):
    u = x ** 2
    n = len(u) - L
    Z = np.column_stack([np.ones(n)] + [u[L - k:len(u) - k] for k in range(1, L + 1)])
    y = u[L:]
    e = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    s = n * (1 - e @ e / ((y - y.mean()) @ (y - y.mean())))
    return s, special.chdtrc(L, s)


def signbias(z, e):
    """Engle and Ng (1993): name, statistic, p-value."""
    a = (e < 0).astype(float)
    Z = np.column_stack([np.ones(len(z)), a, a * e, (1 - a) * e])[:-1]
    y = z[1:] ** 2
    P = np.linalg.pinv(Z.T @ Z)
    b = P @ Z.T @ y
    r = y - Z @ b
    df = len(y) - 4
    s2 = r @ r / df
    t = b / np.sqrt(s2 * np.diag(P))
    J = float(b[1:] @ np.linalg.solve(P[1:, 1:] * s2, b[1:]))
    return [(n, abs(t[i]), 2 * special.stdtr(df, -abs(t[i]))) for i, n in ((1, "Sign bias"), (2, "Negative size bias"), (3, "Positive size bias"))] + [("Joint", J, special.chdtrc(3, J))]


NY = {1: (.353, .47, .748), 2: (.61, .749, 1.07), 3: (.846, 1.01, 1.35), 4: (1.07, 1.24, 1.6), 5: (1.28, 1.47, 1.88), 6: (1.49, 1.68, 2.12), 7: (1.69, 1.9, 2.35), 8: (1.89, 2.11, 2.59), 9: (2.1, 2.32, 2.82), 10: (2.29, 2.54, 3.05), 11: (2.49, 2.75, 3.27), 12: (2.69, 2.96, 3.51), 13: (2.89, 3.15, 3.69), 14: (3.08, 3.34, 3.9), 15: (3.26, 3.54, 4.07), 16: (3.46, 3.75, 4.3), 17: (3.64, 3.95, 4.51), 18: (3.83, 4.14, 4.73), 19: (4.03, 4.33, 4.92), 20: (4.22, 4.52, 5.13)}


def nyblom(U):
    """Stability of each parameter and of all of them (Nyblom 1989; Hansen 1992)."""
    U = U[:, U.any(0)]
    n = len(U)
    H = U.T @ U
    C = U.cumsum(0)
    X = C.T @ C
    return np.diag(X) / (np.diag(H) * n), float(np.trace(X @ np.linalg.pinv(H))) / n


def pearson(u, G):
    """Adjusted goodness of fit of the distribution."""
    n = len(u)
    c = np.histogram(u, G, (0, 1))[0]
    s = ((c - n / G) ** 2).sum() / (n / G)
    return s, special.chdtrc(G - 1, s)


# ================================================================ value at risk
def kupiec(I, p):
    n, x = len(I), int(I.sum())
    l = lambda q: (n - x) * math.log(1 - q) + (x * math.log(q) if x else 0) if 0 < q < 1 else 0.
    a = max(2 * (l(x / n) - l(p)), 0)
    I = I.astype(int)
    c = np.zeros((2, 2))
    np.add.at(c, (I[:-1], I[1:]), 1)
    f = lambda a, b: (a * math.log(a / (a + b)) if a else 0) + (b * math.log(b / (a + b)) if b else 0)
    m = c.sum(0)
    d = max(2 * (f(*c[0]) + f(*c[1]) - f(*m)), 0)
    return a, special.chdtrc(1, a), d, special.chdtrc(1, d), a + d, special.chdtrc(2, a + d)


def dq(I, v, p, L=4):
    """Dynamic quantile test of Engle and Manganelli (2004)."""
    h = I - p
    n = len(h) - L
    if n < L + 5 or not I.any():
        return np.nan, np.nan
    X = np.column_stack([np.ones(n)] + [h[L - k:len(h) - k] for k in range(1, L + 1)] + [v[L:]])
    y = h[L:]
    b = np.linalg.pinv(X.T @ X) @ X.T @ y
    s = float(b @ X.T @ X @ b) / (p * (1 - p))
    k = np.linalg.matrix_rank(X)
    return s, special.chdtrc(k, s)


def estest(y, v, es):
    """McNeil and Frey (2000): mean of the losses beyond the expected shortfall."""
    i = y < v
    x = es[i] - y[i]
    if len(x) < 3 or x.std() == 0:
        return np.nan, np.nan
    t = x.mean() / (x.std() / math.sqrt(len(x) - 1))
    return t, stats.norm.sf(t)


def tick(y, v, p):
    return float(np.mean((p - (y < v)) * (y - v)))


def rolling(y, kw, first, every, moving=True, X=None, V=None, probs=(.01, .05), cb=None):
    """Forecasts one period ahead after `first` periods, estimated again every `every` periods."""
    n = len(y)
    mu, h = np.full(n, np.nan), np.full(n, np.nan)
    pr = {p: (np.full(n, np.nan), np.full(n, np.nan)) for p in probs}
    b, bs = None, []
    for t0 in range(first, n, every):
        a = t0 - first if moving else 0
        t1 = min(t0 + every, n)
        g = Garch(y[a:t0], X=None if X is None else X[a:t0], V=None if V is None else V[a:t0], **kw)
        try:
            g.fit(2, b) if b is not None else g.fit(3)
        except ModelError:
            if b is None:
                raise
            g.b = b
        b = g.b
        e0 = g.run(b)[1]
        dl = {"tgarch": 1., "avgarch": 1.}.get(g.model, 2.) if g.model not in ("aparch", "ngarch", "fiaparch") else g.parts(b)[3][0]
        l, e, hh, _ = g.run(b, y[a:t1], (np.zeros((t1 - a, 0)) if X is None else X[a:t1]), (np.zeros((t1 - a, 0)) if V is None else V[a:t1]), float(np.mean(np.abs(e0) ** dl) ** (2 / dl)))
        s = slice(t0 - a, t1 - a)
        mu[t0:t1], h[t0:t1] = (y[a:t1] - e)[s], hh[s]
        xi, nu = g.tailpar(b)
        for p in probs:
            sd = np.sqrt(hh[s])
            pr[p][0][t0:t1] = mu[t0:t1] + sd * float(ppf(p, g.dist, xi, nu))
            pr[p][1][t0:t1] = mu[t0:t1] + sd * tail(p, g.dist, xi, nu)
        bs.append((t0, b))
        if cb:
            cb((t1 - first) / (n - first))
    return dict(mu=mu, h=h, pr=pr, b=bs)
