"""After an ARIMA model: tests of the innovations, theoretical moments, accuracy of the forecasts."""
import numpy as np
from scipy import stats
from . import acorr, desc
from .arima import psi

BM = {"rw": "Last value", "drift": "Last value with drift", "snaive": "Same season of last year", "mean": "Mean of the past"}


def _lm(e, m, sq=False):
    v = e ** 2 if sq else e
    n = len(v)
    y = v[m:] if sq else v
    Z = np.column_stack([v[m - j:n - j] if sq else np.r_[np.zeros(j), v[:n - j]] for j in range(1, m + 1)] + [np.ones(len(y))])
    u = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    s = len(y) * (1 - u @ u / ((y - y.mean()) @ (y - y.mean())))
    return float(s), float(stats.chi2.sf(s, m))


def cumper(e):
    """Cumulated periodogram of the innovations against the line of white noise (Bartlett 1955): frequencies, path, largest distance, p-value."""
    z = e - e.mean()
    n = len(z)
    k = (n - 1) // 2
    I = np.abs(np.fft.rfft(z)[1:k + 1]) ** 2
    U = np.cumsum(I) / I.sum()
    f = np.arange(1, k + 1) / n
    d = float(np.abs(U - np.arange(1, k + 1) / k).max())
    return f, U, d, float(stats.kstwobign.sf(d * (np.sqrt(k - 1) + .2 + .68 / np.sqrt(k - 1))))


def _reg(y, X):
    """n R-squared of a regression with a constant."""
    Z = np.column_stack([np.ones(len(y)), X])
    u = y - Z @ np.linalg.lstsq(Z, y, rcond=None)[0]
    t = ((y - y.mean()) ** 2).sum()
    return max(1 - u @ u / t, 0.) if t > 0 else 0.


def icss(e, level=.05):
    """Dates where the variance changes: iterated search with the statistic of Sansó, Aragó and Carrion (2004), valid with fat tails and GARCH."""
    n0 = len(e)

    def stat(x):
        n = len(x)
        q = x ** 2
        c = np.cumsum(q)
        s = q.mean()
        l = int(4 * (n / 100) ** .25)
        v = q - s
        w = v @ v / n + 2 / n * sum((1 - j / (l + 1)) * (v[j:] @ v[:-j]) for j in range(1, l + 1))
        k = np.arange(1, n + 1)
        G = (c - k / n * c[-1]) / np.sqrt(max(w, 1e-300) * n)
        i = int(np.argmax(np.abs(G)))
        return abs(G[i]), i, G
    cv = float(stats.kstwobign.ppf(1 - level))
    B = []

    def go(a, b):
        if b - a < 30:
            return
        s, i, _ = stat(e[a:b])
        if s > cv and 10 <= i <= b - a - 10:
            go(a, a + i + 1)
            B.append(a + i + 1)
            go(a + i + 1, b)
    go(0, n0)
    B = sorted(B)
    while B:                                                 # check each date between its neighbours
        E = [0] + B + [n0]
        s = [stat(e[E[i]:E[i + 2]])[0] for i in range(len(B))]
        j = int(np.argmin(s))
        if s[j] >= cv:
            break
        B.pop(j)
    s, i, G = stat(e)
    return B, float(s), float(stats.kstwobign.sf(s)), G, cv


def variance(e, f, lags, s=1, t0=0):
    """Tests of a constant variance: name, statistic, distribution, p-value, null."""
    from . import garch
    n, R, q = len(e), [], e ** 2
    nul = "constant variance"
    for m in lags:
        a, p = _lm(e, m, True)
        R.append((f"Engle ARCH LM, {m} lag{'s' * (m > 1)}", a, f"χ²({m})", p, "no ARCH effects"))
    m = lags[-1]
    P = acorr.acf(q, m)
    w = n * (n + 2) / (n - np.arange(1, m + 1))
    a = float((w * P ** 2).sum())
    R.append((f"McLeod and Li, squares, {m} lags", a, f"χ²({m})", float(stats.chi2.sf(a, m)), "no ARCH effects"))
    X = f - f.mean()
    sd = X.std()
    if sd > 1e-9 * (1 + abs(f.mean())):
        X = X / sd
        g = q / q.mean() - 1
        r2 = _reg(g, X)
        a = r2 * (g @ g) / 2
        R.append(("Breusch and Pagan, on the fitted values", a, "χ²(1)", float(stats.chi2.sf(a, 1)), nul))
        a = n * r2
        R.append(("Koenker, on the fitted values", a, "χ²(1)", float(stats.chi2.sf(a, 1)), nul))
        a = n * _reg(q, np.column_stack([X, X ** 2]))
        R.append(("White, fitted values and their squares", a, "χ²(2)", float(stats.chi2.sf(a, 2)), nul))
        r2 = _reg(np.abs(e), X)
        a = r2 / max(1 - r2, 1e-12) * (n - 2)
        R.append(("Glejser, on the fitted values", a, f"F(1, {n - 2})", float(stats.f.sf(a, 1, n - 2)), nul))
    t = np.arange(1., n + 1)
    a = n * _reg(q, t / n)
    R.append(("Trend in the variance, LM", a, "χ²(1)", float(stats.chi2.sf(a, 1)), nul))
    a = np.sqrt(6 * n / (n * n - 1)) * (t @ q / q.sum() - (n + 1) / 2)
    R.append(("Szroeter, variance that rises over time", float(a), "N(0, 1)", float(stats.norm.sf(a)), nul))
    c = int(3 * n / 8)
    F = q[-c:].sum() / q[:c].sum()
    R.append(("Goldfeld and Quandt, last against first periods", float(F), f"F({c}, {c})", float(2 * min(stats.f.sf(F, c, c), stats.f.cdf(F, c, c))), nul))
    G = [a for a in np.array_split(e, 4)]
    a = stats.levene(*G, center="median")
    R.append(("Brown and Forsythe, four parts of the sample", float(a[0]), f"F(3, {n - 4})", float(a[1]), nul))
    a = stats.bartlett(*G)
    R.append(("Bartlett, four parts of the sample", float(a[0]), "χ²(3)", float(a[1]), nul))
    a = stats.fligner(*G)
    R.append(("Fligner and Killeen, four parts of the sample", float(a[0]), "χ²(3)", float(a[1]), nul))
    if 1 < s <= 24 and n >= 4 * s:
        G = [e[i::s] for i in range(s)]
        a = stats.levene(*G, center="median")
        R.append((f"Brown and Forsythe, between the {s} seasons", float(a[0]), f"F({s - 1}, {n - s})", float(a[1]), "the same variance in every season"))
    B, a, p, _, _ = icss(e)
    R.append(("Sansó, Aragó and Carrion, change of the variance at an unknown date", a, "sup of a Brownian bridge", p, nul))
    try:
        for nm, a, p in garch.signbias((e - e.mean()) / e.std(), e):
            R.append((f"Engle and Ng, {nm[0].lower() + nm[1:]}", float(a), "", float(p), "no asymmetry in the variance"))
    except Exception:
        pass
    return R


def _bn(e):
    """Bai and Ng (2005): skewness, kurtosis and both, valid with dependent data."""
    n = len(e)
    z = e - e.mean()
    s2 = z @ z / n
    s = np.sqrt(s2)
    S, K = (z ** 3).mean() / s ** 3, (z ** 4).mean() / s2 ** 2
    l = int(4 * (n / 100) ** (2 / 9))

    def lr(Z):
        G = Z.T @ Z / n
        for j in range(1, l + 1):
            A = Z[j:].T @ Z[:-j] / n * (1 - j / (l + 1))
            G = G + A + A.T
        return G
    Z = np.column_stack([z ** 3 - S * s ** 3, z, z ** 2 - s2])
    a = np.array([1, -3 * s2, -1.5 * s * S])
    p3 = np.sqrt(n) * S / np.sqrt(a @ lr(Z) @ a / s2 ** 3)
    Z = np.column_stack([z ** 4 - K * s2 ** 2, z, z ** 2 - s2])
    a = np.array([1, -4 * s ** 3 * S, -2 * s2 * K])
    p4 = np.sqrt(n) * (K - 3) / np.sqrt(a @ lr(Z) @ a / s2 ** 4)
    return float(p3), float(p4)


def normality(e, B=1999, seed=1):
    """Tests of a normal distribution."""
    from statsmodels.stats.diagnostic import lilliefors, normal_ad
    from .diag import _dh
    n, R, nul = len(e), [], "normal distribution"
    z = (e - e.mean()) / e.std()
    S, K = (z ** 3).mean(), (z ** 4).mean()
    jb = n / 6 * (S ** 2 + (K - 3) ** 2 / 4)
    R.append(("Jarque and Bera", jb, "χ²(2)", float(stats.chi2.sf(jb, 2)), nul))
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((B, min(n, 1000)))
    m = X.shape[1]
    X = (X - X.mean(1)[:, None]) / X.std(1)[:, None]
    a = m / 6 * ((X ** 3).mean(1) ** 2 + ((X ** 4).mean(1) - 3) ** 2 / 4)
    R.append(("Jarque and Bera, simulated for this sample size", jb, "simulated", float((1 + (a >= jb).sum()) / (B + 1)), nul))
    J = np.sqrt(np.pi / 2) * np.mean(np.abs(e - np.median(e)))
    a = n / 6 * ((((e - e.mean()) ** 3).mean() / J ** 3) ** 2) + n / 64 * (((e - e.mean()) ** 4).mean() / J ** 4 - 3) ** 2
    R.append(("Robust Jarque-Bera, Gel and Gastwirth", float(a), "χ²(2)", float(stats.chi2.sf(a, 2)), nul))
    if n >= 20:
        a = stats.skewtest(e)
        R.append(("Skewness alone, D'Agostino", float(a[0]), "N(0, 1)", float(a[1]), "no skewness"))
        a = stats.kurtosistest(e)
        R.append(("Kurtosis alone, Anscombe and Glynn", float(a[0]), "N(0, 1)", float(a[1]), "kurtosis of 3"))
        a = stats.normaltest(e)
        R.append(("D'Agostino and Pearson", float(a[0]), "χ²(2)", float(a[1]), nul))
        a = _dh(e)
        R.append(("Doornik and Hansen", float(a[0]), "χ²(2)", float(a[2]), nul))
    if n <= 5000:
        a = stats.shapiro(e)
        R.append(("Shapiro and Wilk", float(a[0]), "table", float(a[1]), nul))
        v = stats.norm.ppf((np.arange(1, n + 1) - .375) / (n + .25))
        w = np.corrcoef(np.sort(e), v)[0, 1] ** 2
        u = np.log(n)
        q = (np.log(1 - w) - (-1.2725 + 1.0521 * (np.log(u) - u))) / (1.0308 - .26758 * (np.log(u) + 2 / u))
        R.append(("Shapiro and Francia", float(w), "Royston", float(stats.norm.sf(q)), nul))
    a = normal_ad(e)
    R.append(("Anderson and Darling", float(a[0]), "table", float(a[1]), nul))
    F = stats.norm.cdf(np.sort((e - e.mean()) / e.std(ddof=1)))
    i = np.arange(1, n + 1)
    a = 1 / (12 * n) + ((F - (2 * i - 1) / (2 * n)) ** 2).sum()
    b = a * (1 + .5 / n)
    p = 1 - np.exp(-13.953 + 775.5 * b - 12542.61 * b ** 2) if b < .0275 else 1 - np.exp(-5.903 + 179.546 * b - 1515.29 * b ** 2) if b < .051 else np.exp(.886 - 31.62 * b + 10.897 * b ** 2) if b < .092 else np.exp(1.111 - 34.242 * b + 12.832 * b ** 2) if b < 1.1 else 7e-10
    R.append(("Cramér and von Mises", float(a), "table", float(min(max(p, 0), 1)), nul))
    a = lilliefors(e)
    R.append(("Lilliefors, Kolmogorov-Smirnov", float(a[0]), "table", float(a[1]), nul))
    try:
        a, b = _bn(e)
        R.append(("Bai and Ng, skewness, valid with dependence", a, "N(0, 1)", float(2 * stats.norm.sf(abs(a))), "no skewness"))
        R.append(("Bai and Ng, kurtosis, valid with dependence", b, "N(0, 1)", float(2 * stats.norm.sf(abs(b))), "kurtosis of 3"))
        a = a * a + b * b
        R.append(("Bai and Ng, both", a, "χ²(2)", float(stats.chi2.sf(a, 2)), nul))
    except (np.linalg.LinAlgError, ValueError):
        pass
    return R


def independence(e):
    """Tests of a random order and of independence."""
    n, R = len(e), []
    s = e > np.median(e)
    n1, n2, r = int(s.sum()), int((~s).sum()), 1 + int((s[1:] != s[:-1]).sum())
    m = 2 * n1 * n2 / (n1 + n2) + 1
    a = (r - m) / np.sqrt((m - 1) * (m - 2) / (n1 + n2 - 1))
    two = lambda v: float(2 * stats.norm.sf(abs(v)))
    R.append((f"Runs around the median ({r} runs)", float(a), "N(0, 1)", two(a), "random order"))
    t = int((((e[1:-1] > e[:-2]) & (e[1:-1] > e[2:])) | ((e[1:-1] < e[:-2]) & (e[1:-1] < e[2:]))).sum())
    a = (t - 2 * (n - 2) / 3) / np.sqrt((16 * n - 29) / 90)
    R.append((f"Turning points ({t})", float(a), "N(0, 1)", two(a), "random order"))
    d = int((np.diff(e) > 0).sum())
    a = (d - (n - 1) / 2) / np.sqrt((n + 1) / 12)
    R.append((f"Signs of the differences ({d} rises)", float(a), "N(0, 1)", two(a), "no trend"))
    k = stats.kendalltau(np.arange(n), e)
    R.append(("Rank test of a trend, Mann-Kendall", float(k[0]), "Kendall τ", float(k[1]), "no trend"))
    x = np.sign(e[1:] * e[:-1])
    v = np.arange(1, n)
    y = np.argsort(np.argsort(e)) + 1.                      # rank version of the von Neumann ratio
    b = ((np.diff(y)) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    a = (b - 2) / np.sqrt(4 / n)
    R.append(("Bartels, ranks of neighbours", float(a), "N(0, 1)", two(a), "random order"))
    f, U, d, p = cumper(e)
    R.append(("Cumulated periodogram, Bartlett", d, "Kolmogorov-Smirnov", p, "white noise"))
    I = np.abs(np.fft.rfft(e - e.mean())[1:(n - 1) // 2 + 1]) ** 2
    g = float(I.max() / I.sum())
    q = len(I)
    from scipy.special import gammaln
    j = np.arange(1, min(int(1 / g), q) + 1)
    p = float(np.clip((np.where(j % 2, 1, -1) * np.exp(gammaln(q + 1) - gammaln(j + 1) - gammaln(q - j + 1) + (q - 1) * np.log(np.maximum(1 - j * g, 1e-300)))).sum(), 0, 1)) if q < 1500 and g > 2.5 / q else np.nan
    R.append((f"Fisher's test of a hidden cycle ({n / (1 + int(np.argmax(I))):.1f} periods)", g, "exact", p, "white noise"))
    if 30 <= n <= 1500:
        try:
            for a, m, s, p in desc.bds(e, 4, (1., 1.5)):
                R.append((f"BDS, dimension {m}, distance {a:g} s.d.", s, "N(0, 1)", p, "independent residuals"))
        except Exception:
            pass
    return R


def nonlinear(e, p=2):
    """Tests of nonlinearity left in the residuals."""
    try:
        o, _ = desc.linearity((e - e.mean()) / e.std(), p)
        return [(q["test"] if "test" in q else q.get("name", ""), float(q["stat"]), q.get("dist", ""), float(q["p"]), "linear") for q in o]
    except Exception:
        return []


def stability(m):
    """Parameters and innovations over time: Nyblom and Hansen statistics from the scores, cumulated sums, two halves of the sample."""
    from .arima import Arima
    S = m.scores()
    ok = np.isfinite(S).all(0) & (S.std(0) > 0)
    nm = [n for n, k in zip(list(m.names) + ["Variance"], np.r_[_free(m), True]) if k]
    S = S[:, ok]
    nm = [n for n, k in zip(nm, ok) if k]
    n = len(S)
    S = S - S.mean(0)
    C = np.cumsum(S, 0)
    V = S.T @ S
    L = (C ** 2).sum(0) / (n * np.diag(V))
    q = 1 / np.sqrt(np.diag(V))
    J = float(np.einsum("ij,jk,ik->", C * q, np.linalg.pinv(V * np.outer(q, q)), C * q) / n)
    e = m.resid()
    e = e[np.isfinite(e)]
    z = e / e.std()
    k = len(z)
    cs = np.cumsum(z - z.mean()) / np.sqrt(k)
    cq = np.cumsum(z ** 2) / (z ** 2).sum()
    t = np.arange(1, k + 1) / k
    a = float(np.abs(cs).max())
    R = [("Cumulated sum of the residuals, Ploberger and Krämer", a, "sup of a Brownian bridge", float(stats.kstwobign.sf(a)), "stable mean")]
    b = float(np.sqrt(k / 2) * np.abs(cq - t).max())
    R.append(("Cumulated sum of the squares", b, "sup of a Brownian bridge", float(stats.kstwobign.sf(b)), "stable variance"))
    if isinstance(m, Arima) and type(m) is Arima and n >= 6 * max(m.npar, 2) + 4 * m.s:
        h = len(m.y) // 2
        try:
            f = [Arima(y, m.order, m.seas, m.s, None, (), bool(m.trend), m.method).fit() for y in (m.y[:h], m.y[h:])] if m.k == bool(m.trend) else None
            if f:
                w = Arima(m.y, m.order, m.seas, m.s, None, (), bool(m.trend), m.method).fit()
                k2 = m.npar
                pool = f[0].n * np.log(f[0].s2ml) + f[1].n * np.log(f[1].s2ml)
                N = f[0].n + f[1].n
                lr = float(N * np.log(w.s2ml) - pool)
                R.append(("Same model in the two halves of the sample, likelihood ratio", lr, f"χ²({k2})", float(stats.chi2.sf(max(lr, 0), k2)), "the same coefficients"))
        except Exception:
            pass
    return dict(names=nm, L=L, J=J, rows=R, cs=cs, cq=cq, t=t)


def _free(m):
    r = np.r_[m.free, np.ones(len(m.names) - len(m.free), bool)]
    return r


NY1 = (.353, .47, .748)                                     # one parameter: 10, 5 and 1%


def overfit(m, X=None, names=()):
    """Models with one more coefficient: likelihood-ratio tests that the present orders are enough."""
    from .arima import Arima
    (p, d, q), (P, D, Q) = m.order, m.seas
    k = bool(m.trend)
    X, names = m.x0[:, k:], m.xn[k:]
    out = []
    C = [((p + 1, d, q), (P, D, Q)), ((p, d, q + 1), (P, D, Q))] + ([((p, d, q), (P + 1, D, Q)), ((p, d, q), (P, D, Q + 1))] if m.s > 1 else [])
    base = Arima(m.y, m.order, m.seas, m.s, X, names, k).fit()
    for o, S in C:
        try:
            f = Arima(m.y, o, S, m.s, X, names, k).fit()
        except Exception:
            continue
        a = max(2 * (f.loglik - base.loglik), 0.)
        t = f.cn[{(1, 0, 0, 0): p, (0, 1, 0, 0): o[0] + q, (0, 0, 1, 0): o[0] + o[2] + P, (0, 0, 0, 1): o[0] + o[2] + S[0] + Q}[(o[0] - p, o[2] - q, S[0] - P, S[2] - Q)]]
        out.append((t, a, float(stats.chi2.sf(a, 1)), f.aicc - base.aicc, f.bic - base.bic, f.label()))
    return out


def theory(a, b, m):
    """Autocorrelations and partial ones of the stationary model."""
    p = psi(a, b, np.zeros(0), 3000)
    g = np.array([p[k:] @ p[:len(p) - k] for k in range(m + 1)])
    r = g[1:] / g[0]
    return r, acorr.durbin(r)


def spectrum(a, b, s2, f):
    """Spectral density of the stationary part, frequencies in cycles per period."""
    z = np.exp(-2j * np.pi * np.outer(f, np.arange(1, max(len(a), len(b), 1) + 1)))
    A = 1 - z[:, :len(a)] @ a if len(a) else np.ones(len(f))
    B = 1 + z[:, :len(b)] @ b if len(b) else np.ones(len(f))
    return s2 * np.abs(B / A) ** 2 / (2 * np.pi)


def accuracy(y, f, scale=None):
    """The measures of the R package forecast."""
    i = np.isfinite(y) & np.isfinite(f)
    e, v = (y - f)[i], y[i]
    pc = 100 * e / v if (np.abs(v) > 1e-12).all() else np.full(len(e), np.nan)
    return {"Mean error": e.mean(), "RMSE": np.sqrt(np.mean(e ** 2)), "MAE": np.mean(np.abs(e)), "Median absolute error": np.median(np.abs(e)), "Mean % error": pc.mean(), "MAPE, %": np.mean(np.abs(pc)),
            "MASE": np.mean(np.abs(e)) / scale if scale else np.nan}


def scale(y, s):
    """Mean absolute error of the seasonal last value inside the sample, the divisor of the MASE."""
    k = s if s > 1 and len(y) > s + 2 else 1
    return float(np.mean(np.abs(y[k:] - y[:-k])))


def bench(y, O, H, s):
    """Simple forecasts from the same origins."""
    out = {k: np.full((len(O), H), np.nan) for k in BM if k != "snaive" or s > 1}
    for i, t in enumerate(O):
        h = np.arange(1, H + 1)
        out["rw"][i] = y[t - 1]
        out["drift"][i] = y[t - 1] + h * (y[t - 1] - y[0]) / (t - 1)
        out["mean"][i] = y[:t].mean()
        if s > 1 and t >= s:
            out["snaive"][i] = y[t - s + (h - 1) % s]
    return out


def dm(d, h):
    """Diebold and Mariano (1995) with the correction of Harvey, Leybourne and Newbold (1997)."""
    n = len(d)
    m = d - d.mean()
    v = m @ m / n + 2 * sum((1 - l / h) * (m[l:] @ m[:-l]) / n for l in range(1, min(h, n)))
    if n < 5 or v <= 0:
        return np.nan, np.nan
    s = d.mean() / np.sqrt(v / n) * np.sqrt(max(n + 1 - 2 * h + h * (h - 1) / n, .1) / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))
