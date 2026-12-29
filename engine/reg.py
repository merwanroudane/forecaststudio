"""Regression with time series: long-run covariance matrices, fixed-b and series inference, autoregressive errors, Box-Cox models, rival models."""
import itertools
import numpy as np
from scipy import optimize, stats
from scipy.special import logsumexp
from .base import ModelError
from .lsq import LS, rss

KER = {"bartlett": "Bartlett (Newey-West)", "parzen": "Parzen", "qs": "Quadratic spectral", "tukey": "Tukey-Hanning"}


def kern(x, k):
    x = np.abs(np.asarray(x, float))
    if k == "bartlett":
        return np.maximum(1 - x, 0)
    if k == "parzen":
        return np.where(x <= .5, 1 - 6 * x ** 2 + 6 * x ** 3, np.where(x <= 1, 2 * np.maximum(1 - x, 0) ** 3, 0))
    if k == "tukey":
        return np.where(x <= 1, (1 + np.cos(np.pi * x)) / 2, 0)
    z = 6 * np.pi * x / 5
    with np.errstate(all="ignore"):
        return np.where(x < 1e-8, 1., 3 / z ** 2 * (np.sin(z) / z - np.cos(z)))


def bwidth(u, k="bartlett", how="andrews"):
    """Automatic bandwidth: Andrews (1991) with first-order autoregressions, or Newey and West (1994). In units of the kernel argument: weight = k(j / bandwidth)."""
    n = len(u)
    q = 1 if k == "bartlett" else 2
    c = {"bartlett": 1.1447, "parzen": 2.6614, "qs": 1.3221, "tukey": 1.7462}[k]
    if how == "andrews":
        a = b = d = 0.
        for v in u.T:
            if np.ptp(v) == 0:
                continue
            r = np.clip(v[1:] @ v[:-1] / max(v[:-1] @ v[:-1], 1e-300), -.97, .97)
            s = np.mean((v[1:] - r * v[:-1]) ** 2)
            a += 4 * r * r * s * s / ((1 - r) ** 6 * (1 + r) ** 2)
            b += 4 * r * r * s * s / (1 - r) ** 8
            d += s * s / (1 - r) ** 4
        f = (a if q == 1 else b) / max(d, 1e-300)
    else:
        m = int(np.floor({"bartlett": 4 * (n / 100) ** (2 / 9), "parzen": 4 * (n / 100) ** (4 / 25), "qs": 4 * (n / 100) ** (2 / 25), "tukey": 4 * (n / 100) ** (4 / 25)}[k]))
        w = u.sum(1)
        g = np.array([w[j:] @ w[:n - j] / n for j in range(m + 1)])
        f = (2 * np.sum(np.arange(1, m + 1) ** q * g[1:]) / (g[0] + 2 * g[1:].sum())) ** 2 if m else 0.
    return float(np.clip(c * (f * n) ** (1 / (2 * q + 1)), 1, n))


def lrcov(u, k="bartlett", bw=None, how="andrews", pre=False):
    """Long-run covariance of the rows of u (their sum, divided by n), with the bandwidth used."""
    n, q = u.shape
    D = np.eye(q)
    v = u
    if pre:                                                  # Andrews and Monahan (1992)
        A = np.linalg.lstsq(u[:-1], u[1:], rcond=None)[0].T
        U, s, W = np.linalg.svd(A)
        A = U @ np.diag(np.minimum(s, .97)) @ W
        v = u[1:] - u[:-1] @ A.T
        D = np.linalg.inv(np.eye(q) - A)
    m = len(v)
    b = bwidth(v, k, how) if bw is None else float(bw)
    S = v.T @ v
    w = kern(np.arange(1, m) / b, k)
    for j in np.flatnonzero(np.abs(w) > 1e-12) + 1:
        g = v[j:].T @ v[:m - j]
        S += w[j - 1] * (g + g.T)
    return D @ (S / m) @ D.T, b


def ewc(u, B=None):
    """Equal-weighted cosine estimator of Lazarus, Lewis, Stock and Watson (2018): B terms, then t with B degrees of freedom."""
    n = len(u)
    B = B or max(1, min(int(round(.41 * n ** (2 / 3))), n - 1))
    t = np.arange(1, n + 1) - .5
    C = np.sqrt(2 / n) * np.cos(np.pi * np.outer(np.arange(1, B + 1), t) / n) @ u
    return C.T @ C / B, B


def _sand(m, S):
    return m.n * m.P @ S @ m.P


def fixedb(k, b, reps=20000, n=300, seed=7):
    """Draws of the t statistic when the bandwidth is a fixed share b of the sample (Kiefer and Vogelsang 2005)."""
    d = np.abs(np.subtract.outer(np.arange(n), np.arange(n)))
    K = kern(d / (b * n), k)
    K = K - K.mean(0) - K.mean(1)[:, None] + K.mean()
    w, U = np.linalg.eigh(K)
    w = np.maximum(w, 0)
    i = w > 1e-8 * w.max()
    g = np.random.default_rng(seed)
    q = (g.standard_normal((reps, i.sum())) ** 2) @ w[i] / n
    return np.abs(g.standard_normal(reps)) / np.sqrt(q)


def many(m, k="bartlett", bw=None, how="andrews"):
    """Standard errors of one regression under many assumptions. Rows: name, standard errors, p-values, note."""
    n, K, e, Z, h = m.n, m.k, m.e, m.Z, np.minimum(m.h, 1 - 1e-8)
    out = []

    def add(name, V, p=None, note=""):
        se = np.sqrt(np.maximum(np.diag(V), 0))
        with np.errstate(all="ignore"):
            t = np.abs(m.b / se)
        out.append((name, se, 2 * stats.t.sf(t, m.df) if p is None else p(t), note))
    add("Usual", m.P * m.s2)
    q = lambda w: m.P @ (Z.T * w @ Z) @ m.P
    add("White (HC0)", q(e ** 2))
    add("HC1", q(e ** 2 * n / (n - K)))
    add("HC2", q(e ** 2 / (1 - h)))
    add("HC3", q(e ** 2 / (1 - h) ** 2))
    add("HC4", q(e ** 2 / (1 - h) ** np.minimum(4, n * h / K)))
    u = Z * e[:, None]
    a = n / (n - K)
    L = int(np.floor(4 * (n / 100) ** (2 / 9)))
    S, _ = lrcov(u, "bartlett", L + 1)
    add("Newey-West, rule of thumb", a * _sand(m, S), note=f"{L} lags")
    for w, t in (("andrews", "Andrews bandwidth"), ("nw", "Newey-West bandwidth")):
        S, b = lrcov(u, k, bw if w == how else None, w)
        add(f"{KER[k].split(' (')[0]}, {t}", a * _sand(m, S), note=f"bandwidth {b:.2f}")
    S, b = lrcov(u, "qs", None, "andrews", True)
    add("Quadratic spectral, prewhitened", a * _sand(m, S), note=f"bandwidth {b:.2f}")
    S, B = ewc(u)
    add("Equal-weighted cosines", a * _sand(m, S), lambda t: 2 * stats.t.sf(t, B), f"t with {B} degrees of freedom")
    s = max(1.3 * np.sqrt(n), 2)
    S, b = lrcov(u, "bartlett", s)
    D = fixedb("bartlett", s / n)
    add("Bartlett, fixed-b critical values", _sand(m, S), lambda t: np.array([(np.sum(D >= v) + 1) / (len(D) + 1) for v in t]), f"bandwidth {s:.1f}, 5% critical value {np.quantile(D, .95):.2f}")
    return out


def cumby(m, q=0, s=4):
    """Cumby and Huizinga (1992) in the form of Baum and Schaffer's actest: autocorrelations q+1 ... q+s are zero, allowing for changing variance and lags of y."""
    n, e, Z = m.n, m.e, m.Z
    out = []
    for lo, hi in [(q + 1, q + j) for j in range(1, s + 1)] + [(j, j) for j in range(q + 1, q + s + 1)]:
        E = np.column_stack([np.r_[np.zeros(j), e[:n - j]] for j in range(lo, hi + 1)])
        G = E - Z @ (m.P @ (Z.T @ E))
        g = G.T @ e
        w = G * e[:, None]
        S = w.T @ w
        for j in range(1, q + 1):
            c = w[j:].T @ w[:n - j]
            S += (1 - j / (q + 1)) * (c + c.T)
        v = float(g @ np.linalg.pinv(S) @ g)
        out.append((lo, hi, v, float(stats.chi2.sf(v, hi - lo + 1))))
    return out


# ================================================================ autoregressive errors
def arerr(m, how="pw", it=200, tol=1e-9):
    """First-order autoregressive errors: Prais-Winsten, Cochrane-Orcutt, Hildreth-Lu (grid), maximum likelihood."""
    y, Z, n = m.y, m.Z, m.n
    first = how in ("pw", "ml")

    def tr(r):
        a, B = y[1:] - r * y[:-1], Z[1:] - r * Z[:-1]
        if first:
            s = np.sqrt(1 - r * r)
            a, B = np.r_[s * y[0], a], np.vstack([s * Z[0], B])
        return a, B

    def ssr(r):
        a, B = tr(r)
        return rss(a, B)[0]
    if how in ("hl", "ml"):
        f = (lambda r: ssr(r)) if how == "hl" else (lambda r: n / 2 * np.log(ssr(r) / n) - .5 * np.log(1 - r * r))
        g = np.linspace(-.99, .99, 199)
        i = int(np.argmin([f(r) for r in g]))
        r = float(optimize.minimize_scalar(f, bounds=(g[max(i - 1, 0)], g[min(i + 1, 198)]), method="bounded", options=dict(xatol=1e-10)).x)
        nit = 0
    else:
        r, b = 0., m.b
        for nit in range(1, it + 1):
            e = y - Z @ b
            r1 = float(np.clip(e[1:] @ e[:-1] / (e[:-1] @ e[:-1]), -.9999, .9999))
            a, B = tr(r1)
            b = np.linalg.lstsq(B, a, rcond=None)[0]
            if abs(r1 - r) < tol:
                r = r1
                break
            r = r1
    a, B = tr(r)
    q = LS(a, B, m.names)
    d = np.diff(q.e)
    return dict(m=q, rho=r, dw=float(d @ d / q.ssr), it=nit, se=float(np.sqrt((1 - r * r) / n)))


# ================================================================ explained variance
def shares(m, groups):
    """How the R² divides among groups of regressors: average over all orders of entry (Lindeman, Merenda and Gold), first and last."""
    y = m.y - m.y.mean()
    T = float(y @ y)
    base = [j for j in range(m.k) if not any(j in g for g in groups.values())]
    N = list(groups)
    k = len(N)
    if k > 10:
        return None
    B = m.Z[:, base]
    r2 = {}
    for r in range(k + 1):
        for s in itertools.combinations(range(k), r):
            X = np.column_stack([B] + [m.Z[:, groups[N[i]]] for i in s])
            r2[s] = 1 - rss(m.y, X)[0] / T if X.shape[1] else 0.
    out = []
    from math import factorial as F
    for i in range(k):
        o = [a for a in range(k) if a != i]
        v = 0.
        for r in range(k):
            for s in itertools.combinations(o, r):
                v += F(r) * F(k - r - 1) / F(k) * (r2[tuple(sorted(s + (i,)))] - r2[s])
        out.append((N[i], v, r2[(i,)] - r2[()], r2[tuple(range(k))] - r2[tuple(o)]))
    return out, r2[()], r2[tuple(range(k))]


def partialplot(m, j):
    """Added-variable plot: both variables after the other regressors are taken out."""
    o = [i for i in range(m.k) if i != j]
    return rss(m.Z[:, j], m.Z[:, o])[1], rss(m.y, m.Z[:, o])[1]


# ================================================================ Box-Cox
def bc(x, l):
    x = np.asarray(x, float)
    return np.log(x) if abs(l) < 1e-10 else np.expm1(l * np.log(x)) / l


def boxcox(y, X, F, kind="lhs"):
    """Maximum likelihood of the Box-Cox model: lhs (y only), rhs (regressors only), same (one power), both (two powers). Tests of the powers -1, 0 and 1."""
    if kind != "rhs" and (y <= 0).any():
        raise ModelError("The Box-Cox transformation needs a dependent variable with positive values only.")
    if kind != "lhs" and (X <= 0).any():
        raise ModelError("The Box-Cox transformation needs regressors with positive values only. Transform only the dependent variable, or leave these regressors out.")
    n = len(y)
    ly = np.log(y).sum() if kind != "rhs" else 0.
    th = lambda p: (p[0], p[0]) if kind == "same" else (p[0], 1.) if kind == "lhs" else (1., p[0]) if kind == "rhs" else (p[0], p[1])

    def ll(p):
        a, b = th(p)
        v = bc(y, a) if kind != "rhs" else y
        Z = np.column_stack([F] + [bc(X[:, j], b) if kind != "lhs" else X[:, j] for j in range(X.shape[1])])
        return -n / 2 * (np.log(2 * np.pi * rss(v, Z / np.maximum(np.abs(Z).max(0), 1e-300))[0] / n) + 1) + (a - 1) * ly
    g = np.linspace(-3, 3, 61)
    if kind != "both":
        P = np.array([ll([v]) for v in g])
        i = int(np.argmax(P))
        o = optimize.minimize_scalar(lambda v: -ll([v]), bounds=(g[max(i - 1, 0)], g[min(i + 1, 60)]), method="bounded", options=dict(xatol=1e-9))
        p, L = np.array([o.x]), -o.fun
        gx = np.linspace(p[0] - 2, p[0] + 2, 161)
        prof = (gx, np.array([ll([v]) for v in gx]))
        test = [((v,), 2 * (L - ll([v]))) for v in (-1., 0., 1.)]
    else:
        g = np.linspace(-2, 2, 17)
        G = np.array([[ll([a, b]) for b in g] for a in g])
        i, j = np.unravel_index(np.argmax(G), G.shape)
        o = optimize.minimize(lambda v: -ll(v), [g[i], g[j]], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=2000))
        p, L = o.x, -o.fun
        g = np.linspace(-2, 2, 33)
        prof = (g, np.array([[ll([a, b]) for b in g] for a in g]))
        test = [((v, v), 2 * (L - ll([v, v]))) for v in (-1., 0., 1.)] + [((0., 1.), 2 * (L - ll([0., 1.]))), ((1., 0.), 2 * (L - ll([1., 0.])))]
    d = len(p)
    h = 1e-3
    H = np.zeros((d, d))
    I = np.eye(d) * h
    for a in range(d):
        for b in range(d):
            H[a, b] = (ll(p + I[a] + I[b]) - ll(p + I[a] - I[b]) - ll(p - I[a] + I[b]) + ll(p - I[a] - I[b])) / (4 * h * h)
    try:
        se = np.sqrt(np.diag(np.linalg.inv(-H)))
    except np.linalg.LinAlgError:
        se = np.full(d, np.nan)
    a, b = th(p)
    v = bc(y, a) if kind != "rhs" else y
    W = np.column_stack([bc(X[:, j], b) if kind != "lhs" else X[:, j] for j in range(X.shape[1])])
    return dict(p=p, se=se, ll=L, prof=prof, test=[(t, max(s, 0), float(stats.chi2.sf(max(s, 0), d))) for t, s in test], y=v, X=W, a=a, b=b, kind=kind)


def linlog(y, X, F, lagy=None):
    """Level or logarithm of y: PE test of MacKinnon, White and Davidson (1983), Bera and McAleer (1989), and the comparison of the likelihoods."""
    if (y <= 0).any():
        raise ModelError("This comparison needs a dependent variable with positive values only.")
    lx = [np.log(X[:, j]) if (X[:, j] > 0).all() else X[:, j] for j in range(X.shape[1])]
    A, B = np.column_stack([F, X]), np.column_stack([F] + lx)
    A, B = A / np.abs(A).max(0), B / np.abs(B).max(0)
    ma, mb = LS(y, A), LS(np.log(y), B)
    out = []
    if (ma.fit > 0).all():
        q = LS(y, np.column_stack([A, mb.fit - np.log(ma.fit)]))
        out.append(("PE test, levels are right", q.t[-1], q.p[-1], "linear in levels"))
        r = rss(np.log(ma.fit), B)[1]
        q = LS(np.log(y), np.column_stack([B, r]))
        bm2 = (q.t[-1], q.p[-1])
    else:
        bm2 = None
    q = LS(np.log(y), np.column_stack([B, ma.fit - np.exp(mb.fit)]))
    out.append(("PE test, logarithms are right", q.t[-1], q.p[-1], "linear in logarithms"))
    r = rss(np.exp(mb.fit), A)[1]
    q = LS(y, np.column_stack([A, r]))
    out.append(("Bera-McAleer, levels are right", q.t[-1], q.p[-1], "linear in levels"))
    if bm2:
        out.append(("Bera-McAleer, logarithms are right", *bm2, "linear in logarithms"))
    gm = np.exp(np.log(y).mean())
    s1, s2 = ma.ssr / gm ** 2, mb.ssr
    c = len(y) / 2 * abs(np.log(s1 / s2))
    out.append(("Box-Cox comparison of the two fits", c, float(stats.chi2.sf(c, 1)), "both fit equally well; " + ("logarithms fit better" if s2 < s1 else "levels fit better")))
    return out, ma, mb


# ================================================================ rival models
def _cox(y, X, Z):
    """Cox (1961) statistic of Pesaran (1974): X against Z."""
    n = len(y)
    kx, kz = X.shape[1], Z.shape[1]
    sx, ex = rss(y, X)
    sz, _ = rss(y, Z)
    f = y - ex
    a, ez = rss(f, Z)
    szx = sx / n + a / n
    c = n / 2 * np.log((sz / n) / szx)
    r = rss(ez, X)[1]
    z = c / np.sqrt(max(sx / n / szx ** 2 * (r @ r), 1e-300))
    return float(z), float(2 * stats.norm.sf(abs(z)))


def rivals(y, X, Z, F, B=999, seed=1):
    """Two sets of regressors for the same variable. Tests in both directions, fit measures, bootstrap of the J test."""
    n = len(y)
    A, C = (np.column_stack([F, v]) for v in (X, Z))
    A, C = A / np.abs(A).max(0), C / np.abs(C).max(0)
    if n - A.shape[1] - C.shape[1] < 5:
        raise ModelError("Too few periods for the two models together.")
    ma, mb = LS(y, A), LS(y, C)
    rng = np.random.default_rng(seed)
    out = []
    for i, (p, q, P, Q) in enumerate(((ma, mb, A, C), (mb, ma, C, A))):
        w = f"model {i + 1} is right"
        _, r = rss(q.fit, P)
        if r @ r < 1e-10 * (q.fit @ q.fit):
            raise ModelError(f"Model {2 - i} is contained in model {i + 1}. Use an F test on the regression page instead.")
        j = LS(y, np.column_stack([P, q.fit]))
        out.append((i + 1, "J test (Davidson and MacKinnon 1981)", j.t[-1], j.p[-1], w))
        Qp, Qq = np.linalg.qr(P)[0], np.linalg.qr(Q)[0]
        if B:                                                # the J test rejects too often; the bootstrap repairs it (Godfrey 1998, Davidson and MacKinnon 2002)
            u = p.e * np.sqrt(n / (n - p.k))
            Y = p.fit[:, None] + u[rng.integers(0, n, (n, B))]
            h = Qq @ (Qq.T @ Y)
            R = h - Qp @ (Qp.T @ h)
            E = Y - Qp @ (Qp.T @ Y)
            g = (R * E).sum(0) / (R * R).sum(0)
            s = ((E - g * R) ** 2).sum(0) / (n - p.k - 1)
            T = g / np.sqrt(s / (R * R).sum(0))
            out.append((i + 1, "J test, bootstrap p-value", j.t[-1], (np.sum(np.abs(T) >= abs(j.t[-1])) + 1) / (B + 1), w))
        f = Qq @ (Qq.T @ p.fit)
        ja = LS(y, np.column_stack([P, f]))
        out.append((i + 1, "JA test (Fisher and McAleer 1981)", ja.t[-1], ja.p[-1], w))
        z, pz = _cox(y, P, Q)
        out.append((i + 1, "Cox test (Pesaran 1974)", z, pz, w))
        U, s, _ = np.linalg.svd(np.column_stack([P, Q]), full_matrices=False)
        k = int((s > 1e-9 * s[0]).sum())
        e = y - U[:, :k] @ (U[:, :k].T @ y)
        d = k - p.k
        F_ = (p.ssr - e @ e) / d / (e @ e / (n - k))
        out.append((i + 1, f"Encompassing F({d}, {n - k})", F_, float(stats.f.sf(F_, d, n - k)), w))
    joint = [rivaljoint(y, A, C), rivaljoint(y, C, A)]
    la, lb = (-.5 * (np.log(2 * np.pi * v.ssr / n) + v.e ** 2 / (v.ssr / n)) for v in (ma, mb))
    d = la - lb
    om = d.std()
    fit = []
    for nm, adj in (("Vuong (1989)", 0), ("Vuong, corrected by AIC", mb.k - ma.k), ("Vuong, corrected by BIC", (mb.k - ma.k) * np.log(n) / 2)):
        v = (d.sum() + adj) / (np.sqrt(n) * om)
        fit.append((nm, v, 2 * stats.norm.sf(abs(v)), "both models are equally close to the truth" + ("; model 1 is closer" if v > 0 else "; model 2 is closer")))
    a = d + (mb.k - ma.k) * np.log(n) / (2 * n)
    b = int((a > 0).sum())
    fit.append(("Clarke (2007), sign test", b, float(min(1, 2 * stats.binom.cdf(min(b, n - b), n, .5))), "both models are equally close to the truth" + ("; model 1 is closer" if b > n / 2 else "; model 2 is closer")))
    return dict(tests=out, fit=fit, ma=ma, mb=mb, joint=joint)


def alternatives(m, vce="hc3", bw=None):
    """The same equation by other estimators: robust to outliers, median, weighted for changing variance, ridge. Returns name -> (b, se, note, weights)."""
    from .qr import QR
    y, Z, n, k = m.y, m.Z, m.n, m.k
    sc = np.sqrt((Z ** 2).mean(0))
    X = Z / sc
    out = {"Least squares": (m.b, m.se, "", None)}

    def rob(kind):
        b = QR(y, X, [.5], m.names).B[0] if kind == "bi" else m.b * sc
        c = 1.345 if kind == "hub" else 4.685
        s = None
        for _ in range(200):
            e = y - X @ b
            if kind == "hub" or s is None:
                s = np.median(np.abs(e)) / .6744897501960817
            if s <= 0:
                raise ModelError("More than half of the residuals are the same.")
            u = e / s / c
            w = np.minimum(1, 1 / np.maximum(np.abs(u), 1e-12)) if kind == "hub" else np.where(np.abs(u) < 1, (1 - u ** 2) ** 2, 0)
            q = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
            d = np.abs(q - b).max()
            b = q
            if d < 1e-9 * (1 + np.abs(b).max()):
                break
        r = (y - X @ b) / s
        psi, dp = r * w, (np.abs(r) <= c).astype(float) if kind == "hub" else np.where(np.abs(r) < c, (1 - (r / c) ** 2) * (1 - 5 * (r / c) ** 2), 0)
        mm = dp.mean()
        K = 1 + k / n * dp.var() / mm ** 2                   # Huber (1981)
        V = K ** 2 * (psi @ psi) / (n - k) * s ** 2 / mm ** 2 * np.linalg.inv(X.T @ X)
        return b / sc, np.sqrt(np.diag(V)) / sc, f"{int((w < .5).sum())} periods count less than half", w
    for a, kd in (("Huber, robust to outliers", "hub"), ("Tukey bisquare, robust to outliers", "bi")):
        try:
            out[a] = rob(kd)
        except (ModelError, np.linalg.LinAlgError, ZeroDivisionError):
            pass
    try:
        q = QR(y, X, [.5], m.names)
        out["Least absolute deviations (median)"] = (q.B[0] / sc, q.s[0] / sc, "Standard errors for errors that are not identical", None)
    except (ModelError, np.linalg.LinAlgError):
        pass
    A = X[:, np.ptp(X, 0) > 1e-12]
    A = np.column_stack([np.ones(n), A])
    g = np.linalg.lstsq(A, np.log(np.maximum(m.e ** 2, 1e-12 * m.s2)), rcond=None)[0]
    h = np.exp(np.clip(A @ g, -30 + np.log(m.s2), 30 + np.log(m.s2)))
    w = 1 / np.sqrt(h / h.mean())
    try:
        q = LS(y * w, Z * w[:, None], m.names, "hc1")
        out["Weighted, variance from the regressors"] = (q.b, q.se, "Harvey (1976), robust standard errors", w ** 2 / (w ** 2).max())
    except ModelError:
        pass
    c = np.ptp(Z, 0) < 1e-12                                 # ridge: the constant is not shrunk
    xm, xs = X[:, ~c].mean(0) if c.any() else 0, X[:, ~c]
    U, d, Vt = np.linalg.svd(xs - xm, full_matrices=False)
    yy = y - y.mean() if c.any() else y
    uy = U.T @ yy
    L = d[0] ** 2 * np.logspace(-8, 1, 91)
    gcv = [np.sum((yy - U @ (d ** 2 / (d ** 2 + l) * uy)) ** 2) / n / (1 - (np.sum(d ** 2 / (d ** 2 + l)) + c.sum()) / n) ** 2 for l in L]
    l = L[int(np.argmin(gcv))]
    f = d / (d ** 2 + l)
    b = np.zeros(k)
    b[~c] = Vt.T @ (f * uy)
    se = np.full(k, np.nan)
    se[~c] = np.sqrt(np.einsum("ij,j,ij->i", Vt.T, f ** 2, Vt.T) * m.s2)
    if c.any():
        b[np.flatnonzero(c)[0]] = (y.mean() - xm @ b[~c]) / X[0, np.flatnonzero(c)[0]]
    out["Ridge, penalty by cross validation"] = (b / sc, se / sc, f"Shrinks to {100 * np.sum(d ** 2 / (d ** 2 + l)) / len(d):.0f}% of the free coefficients; the standard errors ignore the bias", None)
    return out


def instruments(y, Z, en, I, names, vce="ols", bw=None):
    """Two-stage least squares with its tests. en: columns of Z that are endogenous. I: excluded instruments."""
    from .dlag import tsls
    ex = [j for j in range(Z.shape[1]) if j not in en]
    W = np.column_stack([Z[:, ex], I])
    n, q, k = len(y), I.shape[1], len(en)
    if q < k:
        raise ModelError(f"{k} endogenous regressors need at least {k} instruments.")
    if n - W.shape[1] < 5:
        raise ModelError("Too many instruments for this sample.")
    m = tsls(y, Z, W, names, vce, bw)
    o = LS(y, Z, names, vce, bw)
    first, V = [], []
    for j in en:
        a = LS(Z[:, j], W, None, vce, bw)
        w = a.wald(a.pick(range(len(ex), W.shape[1])))
        r0 = rss(Z[:, j], Z[:, ex])[0]
        first.append((names[j], w["F"], w["p"], 1 - a.ssr / r0))
        V.append(a.e)
    a = LS(y, np.column_stack([Z, *V]), None, vce, bw)
    w = a.wald(a.pick(range(Z.shape[1], Z.shape[1] + k)))
    t = [("Wu-Hausman: are the instruments needed?", w["F"], w["p"], "the regressors are exogenous, least squares is fine")]
    a = LS(y, W, None, vce, bw)
    w = a.wald(a.pick(range(len(ex), W.shape[1])))
    t.append(("Anderson-Rubin, valid with weak instruments", w["F"], w["p"], "the coefficients of the endogenous regressors are zero"))
    if q > k:
        u = m.e
        s = n * (1 - rss(u, W)[0] / float(u @ u))
        t.append((f"Sargan, χ²({q - k})", s, float(stats.chi2.sf(s, q - k)), "the instruments are valid"))
        G = W * u[:, None]
        G = G / np.sqrt((W ** 2).mean(0))
        S = G.T @ G / n
        L = 0 if vce != "hac" else int(bw or 4)
        for j in range(1, L + 1):
            c = G[j:].T @ G[:-j] / n
            S += (1 - j / (L + 1)) * (c + c.T)
        X = W / np.sqrt((W ** 2).mean(0))
        Q = X.T @ Z
        Si = np.linalg.pinv(S)
        b = np.linalg.solve(Q.T @ Si @ Q, Q.T @ Si @ (X.T @ y))
        g = X.T @ (y - Z @ b) / n
        J = float(n * g @ Si @ g)
        t.append((f"Hansen J, robust, χ²({q - k})", J, float(stats.chi2.sf(J, q - k)), "the instruments are valid"))
    return dict(m=m, ols=o, first=first, tests=t)


def rivaljoint(y, P, Q, lags=1):
    """Rival regressors tested together with autocorrelation, changing variance and non-normal errors (Bera, McAleer and Pesaran 1989). Null: the model P with well-behaved errors."""
    n = len(y)
    u = rss(y, P)[1]
    f = y - rss(y, Q)[1]
    s2 = float(u @ u) / n
    L = np.column_stack([np.r_[np.zeros(j), u[:-j]] for j in range(1, lags + 1)] + [f])
    V = (u * (f - f.mean()) / f.std())[:, None]             # its product with u is the score of the variance; twice the usual variance
    r = ((u ** 3 - 3 * s2 * u) / (4 * s2 ** 1.5))[:, None]
    S = lambda *a: rss(y, np.column_stack([P, *a]))[0]
    full = S(L, V, r)
    d = n - P.shape[1] - L.shape[1] - 2
    v = full / d
    c = [(S(V, r) - full) / v, (S(L, r) - full) / v / 2, (S(L, V) - full) / v / 7]
    k = [L.shape[1], 1, 1]
    out = [("Autocorrelation and the rival regressors", c[0], k[0]), ("Changing variance", c[1], 1), ("Non-normal errors", c[2], 1), ("All together", sum(c), sum(k))]
    return [(a, float(max(b, 0)), e, float(stats.f.sf(max(b, 0) / e, e, d))) for a, b, e in out]


def average(ms, by="BIC"):
    """Weights of the models from an information criterion."""
    v = np.array([m.ic()[by] for m in ms])
    return np.exp(-.5 * v - logsumexp(-.5 * v))
