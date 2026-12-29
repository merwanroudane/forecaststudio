"""Least squares for one equation: covariance choices, diagnostic tests, stability tests, recursive and rolling estimates."""
import numpy as np
from scipy import stats
from .base import ModelError


class LS:
    """Least squares of y on Z with a covariance matrix: ols, hc1, hc3 or hac (Bartlett)."""

    def __init__(self, y, Z, names=None, vce="ols", bw=None):
        self.y, self.Z = np.asarray(y, float), np.asarray(Z, float)
        n, k = self.Z.shape
        self.n, self.k, self.df = n, k, n - k
        self.names = list(names) if names is not None else [f"x{i}" for i in range(k)]
        if n - k < 2:
            raise ModelError(f"The equation has {k} coefficients for {n} periods. Use fewer lags or fewer variables.")
        s = np.sqrt((self.Z ** 2).sum(0))
        if (s == 0).any():
            raise ModelError(f"{self.names[int(np.argmin(s))]} is zero in the whole sample.")
        q, r = np.linalg.qr(self.Z / s)
        d = np.abs(np.diag(r))
        if d.min() < 1e-9 * d.max():
            raise ModelError(f"{self.names[int(np.argmin(d))]} is an exact combination of the other terms of the equation. Leave one of them out.")
        ri = np.linalg.inv(r) / s[:, None]
        self.b = ri @ (q.T @ self.y)
        self.P = ri @ ri.T                                  # inverse of Z'Z
        self.fit = self.Z @ self.b
        self.e = self.y - self.fit
        self.h = (q ** 2).sum(1)
        self.ssr = float(self.e @ self.e)
        self.s2 = self.ssr / self.df
        self.vce, self.bw = vce, bw
        self.V = self.cov(vce, bw)
        self.se = np.sqrt(np.maximum(np.diag(self.V), 0))
        with np.errstate(all="ignore"):
            self.t = self.b / self.se
        self.p = 2 * stats.t.sf(np.abs(self.t), self.df)
        yd = self.y - self.y.mean()
        self.r2 = 1 - self.ssr / (yd @ yd)
        self.ar2 = 1 - (1 - self.r2) * (n - 1) / self.df
        self.ll = -n / 2 * (np.log(2 * np.pi * self.ssr / n) + 1)

    def cov(self, vce="ols", bw=None):
        n, k = self.n, self.k
        if vce == "ols":
            return self.P * self.s2
        if vce in ("hc1", "hc3"):
            w = self.e ** 2 * (n / (n - k) if vce == "hc1" else 1 / np.maximum(1 - self.h, 1e-8) ** 2)
            return self.P @ (self.Z.T * w @ self.Z) @ self.P
        u = self.Z * self.e[:, None]
        L = int(np.floor(4 * (n / 100) ** (2 / 9))) if bw is None else int(bw)
        S = u.T @ u
        for j in range(1, L + 1):
            g = u[j:].T @ u[:-j]
            S += (1 - j / (L + 1)) * (g + g.T)
        return self.P @ S @ self.P * n / (n - k)

    def ic(self):
        n, k = self.n, self.k
        a = -2 * self.ll
        return {"AIC": a + 2 * k, "BIC": a + k * np.log(n), "HQ": a + 2 * k * np.log(np.log(n)), "AICc": a + 2 * k + 2 * k * (k + 1) / max(n - k - 1, 1)}

    def wald(self, R, r=0.):
        """F form of the test of R b = r."""
        R = np.atleast_2d(R)
        d = R @ self.b - r
        q = R.shape[0]
        S = R @ self.V @ R.T
        if hasattr(self, "red"):                            # rows that the restrictions already fix do not count
            w, U = np.linalg.eigh(S)
            ok = w > 1e-10 * max(w.max(), 1e-300)
            q = int(ok.sum())
            if not q:
                return dict(F=np.nan, chi2=np.nan, df=0, p=np.nan, pchi=np.nan)
            W = float(((U[:, ok].T @ d) ** 2 / w[ok]).sum())
        else:
            W = float(d @ np.linalg.solve(S, d))
        return dict(F=W / q, chi2=W, df=q, p=float(stats.f.sf(W / q, q, self.df)), pchi=float(stats.chi2.sf(W, q)))

    def pick(self, idx):
        R = np.zeros((len(idx), self.k))
        R[np.arange(len(idx)), idx] = 1
        return R


def basis(R, tol=1e-10):
    """Null space of R written with free columns kept as they are: b = H f. Returns H and the positions of the free coefficients."""
    A = np.atleast_2d(np.asarray(R, float))[:, ::-1].copy()     # the last coefficients of each restriction are the ones that are replaced
    m, k = A.shape
    piv, r = [], 0
    for c in range(k):
        if r == m:
            break
        i = r + int(np.argmax(np.abs(A[r:, c])))
        if abs(A[i, c]) < tol:
            continue
        A[[r, i]] = A[[i, r]]
        A[r] /= A[r, c]
        for j in range(m):
            if j != r:
                A[j] -= A[j, c] * A[r]
        piv.append(c)
        r += 1
    free = [c for c in range(k) if c not in piv]
    H = np.zeros((k, len(free)))
    for a, c in enumerate(free):
        H[c, a] = 1
        for i, q in enumerate(piv):
            H[q, a] = -A[i, c]
    H = H[::-1, ::-1]
    return np.ascontiguousarray(H), [k - 1 - c for c in free][::-1]


class RLS(LS):
    """Least squares under R b = 0. The coefficients keep their full length; `red` is the regression on the free ones."""

    def __init__(self, y, Z, names, R, vce="ols", bw=None):
        self.H, self.free = basis(R)
        g = LS(y, np.asarray(Z, float) @ self.H, [names[i] for i in self.free], vce, bw)
        self.red, self.R = g, np.atleast_2d(R)
        self.y, self.Z, self.names, self.vce, self.bw = g.y, np.asarray(Z, float), list(names), vce, bw
        self.n, self.k, self.df = g.n, self.Z.shape[1], g.df
        for a in ("fit", "e", "h", "ssr", "s2", "r2", "ar2", "ll"):
            setattr(self, a, getattr(g, a))
        self.b, self.P, self.V = self.H @ g.b, self.H @ g.P @ self.H.T, self.H @ g.V @ self.H.T
        self.se = np.sqrt(np.maximum(np.diag(self.V), 0))
        self.se[self.se < 1e-12 * (1 + np.abs(self.b))] = np.nan
        with np.errstate(all="ignore"):
            self.t = self.b / self.se
        self.p = 2 * stats.t.sf(np.abs(self.t), self.df)

    def cov(self, vce="ols", bw=None):
        return self.H @ self.red.cov(vce, bw) @ self.H.T

    def ic(self):
        return self.red.ic()


def rss(y, X):
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return float(e @ e), e


# ================================================================ diagnostic tests
def _row(group, name, stat, dist, p, null):
    return dict(Group=group, Test=name, Statistic=float(stat), Distribution=dist, p=float(p), Null=null)


def bg(m, L):
    """Breusch-Godfrey with zeros before the sample: LM and F forms."""
    n, e = m.n, m.e
    E = np.column_stack([np.r_[np.zeros(j), e[:n - j]] for j in range(1, L + 1)])
    r1, _ = rss(e, np.column_stack([m.Z, E]))
    LM = n * (1 - r1 / m.ssr)
    d = n - m.k - L
    F = (m.ssr - r1) / L / (r1 / d) if d > 0 else np.nan
    return LM, stats.chi2.sf(LM, L), F, stats.f.sf(F, L, d) if d > 0 else np.nan


def auxr2(d, X):
    X = np.column_stack([np.ones(len(d)), X])
    r = np.linalg.matrix_rank(X)
    s, _ = rss(d, X)
    v = d - d.mean()
    return 1 - s / (v @ v), r - 1


def diagnostics(m, lags=4, per=None, cross=True):
    """Serial correlation, heteroskedasticity, ARCH, normality and functional form."""
    n, e, Z, S = m.n, m.e, m.Z, []
    h0 = "no serial correlation"
    d = np.diff(e)
    S.append(_row("Serial correlation", "Durbin-Watson", d @ d / m.ssr, "about 2 without correlation", np.nan, h0))
    for L in sorted({1, 2, lags} | ({per} if per and per > 1 and per < n // 5 else set())):
        a = bg(m, L)
        S.append(_row("Serial correlation", f"Breusch-Godfrey LM, {L} lag{'s' * (L > 1)}", a[0], f"χ²({L})", a[1], h0))
        S.append(_row("Serial correlation", f"Breusch-Godfrey F, {L} lag{'s' * (L > 1)}", a[2], f"F({L}, {n - m.k - L})", a[3], h0))
    r = np.array([e[j:] @ e[:n - j] for j in range(1, lags + 1)]) / m.ssr
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    S.append(_row("Serial correlation", f"Ljung-Box, {lags} lag{'s' * (lags > 1)}", Q, f"χ²({lags})", stats.chi2.sf(Q, lags), h0))
    h0, e2 = "constant variance", e ** 2
    X = Z[:, np.ptp(Z, 0) > 0]
    X = X / np.abs(X).max(0)
    if X.shape[1]:
        R, q = auxr2(e2, X)
        S.append(_row("Heteroskedasticity", "Breusch-Pagan, Koenker form", n * R, f"χ²({q})", stats.chi2.sf(n * R, q), h0))
        W = np.column_stack([X, X ** 2])
        if cross and X.shape[1] * (X.shape[1] + 3) // 2 < n // 3:
            W = np.column_stack([W] + [X[:, i] * X[:, j] for i in range(X.shape[1]) for j in range(i)])
        if W.shape[1] < n - 5:
            R, q = auxr2(e2, W)
            S.append(_row("Heteroskedasticity", "White" + ("" if W.shape[1] > 2 * X.shape[1] else ", without cross terms"), n * R, f"χ²({q})", stats.chi2.sf(n * R, q), h0))
        R, q = auxr2(e2, m.fit)
        cw = R * np.sum((e2 - e2.mean()) ** 2) / (2 * (m.ssr / n) ** 2)
        S.append(_row("Heteroskedasticity", "Breusch-Pagan-Cook-Weisberg, fitted values, normal errors", cw, f"χ²({q})", stats.chi2.sf(cw, q), h0))
    for L in sorted({1, lags}):
        R, q = auxr2(e2[L:], np.column_stack([e2[L - j:n - j] for j in range(1, L + 1)]))
        S.append(_row("Heteroskedasticity", f"ARCH LM, {L} lag{'s' * (L > 1)}", (n - L) * R, f"χ²({L})", stats.chi2.sf((n - L) * R, L), "no ARCH effects"))
    u = e - e.mean()
    s = np.sqrt(np.mean(u ** 2))
    sk, ku = np.mean(u ** 3) / s ** 3, np.mean(u ** 4) / s ** 4
    JB = n / 6 * (sk ** 2 + (ku - 3) ** 2 / 4)
    S.append(_row("Normality", f"Jarque-Bera (skewness {sk:.2f}, kurtosis {ku:.2f})", JB, "χ²(2)", stats.chi2.sf(JB, 2), "normal errors"))
    if n <= 5000:
        w = stats.shapiro(e)
        S.append(_row("Normality", "Shapiro-Wilk", w.statistic, "table", w.pvalue, "normal errors"))
    f = m.fit / np.abs(m.fit).max() if np.ptp(m.fit) else m.fit
    for q in (1, 2, 3):
        X = np.column_stack([Z] + [f ** (j + 2) for j in range(q)])
        if np.linalg.matrix_rank(X) == X.shape[1] and n - X.shape[1] > 1:
            r1, _ = rss(m.y, X)
            F = (m.ssr - r1) / q / (r1 / (n - X.shape[1]))
            S.append(_row("Functional form", f"RESET, powers up to {q + 1}", F, f"F({q}, {n - X.shape[1]})", stats.f.sf(F, q, n - X.shape[1]), "the functional form is right"))
    return S


# ================================================================ stability
def recursive(m, start=None):
    """Recursive coefficients, standard errors and standardised one-step residuals."""
    n, k = m.n, m.k
    s = np.abs(m.Z).max(0)
    Z = m.Z / s
    a = max(k, start or k)
    while a < n - 2 and np.linalg.cond(Z[:a]) > 1e5:       # dummies may be constant at the start
        a += 1
    P = np.linalg.pinv(Z[:a].T @ Z[:a])
    b = P @ Z[:a].T @ m.y[:a]
    B, SE, w = np.full((n, k), np.nan), np.full((n, k), np.nan), np.full(n, np.nan)
    ssr = float(np.sum((m.y[:a] - Z[:a] @ b) ** 2))
    B[a - 1] = b
    for t in range(a, n):
        if (t - a) % 40 == 0:                               # exact restart, so rounding does not build up
            P = np.linalg.pinv(Z[:t].T @ Z[:t])
            b = np.linalg.lstsq(Z[:t], m.y[:t], rcond=None)[0]
            ssr = float(np.sum((m.y[:t] - Z[:t] @ b) ** 2))
        x = Z[t]
        g = P @ x
        f = 1 + x @ g
        v = m.y[t] - x @ b
        f = max(f, 1.)
        w[t] = v / np.sqrt(f)
        b = b + g * v / f
        P = P - np.outer(g, g) / f
        ssr += v * v / f
        B[t] = b
        if t + 1 > k:
            SE[t] = np.sqrt(np.maximum(np.diag(P), 0) * max(ssr, 0) / (t + 1 - k))
    return B / s, SE / s, w, a


def cusum(m, level=.05):
    """CUSUM and CUSUM of squares of the recursive residuals (Brown, Durbin and Evans 1975), OLS-CUSUM (Ploberger and Kramer 1992)."""
    B, SE, w, a = recursive(m)
    u = w[a:]
    r = len(u)
    u = np.where(np.isfinite(u), u, 0.)
    s = np.sqrt(np.sum((u - u.mean()) ** 2) / (r - 1))
    W = np.cumsum(u) / s
    j = np.arange(1, r + 1)
    c = {.01: 1.143, .05: .948, .1: .850}[level]
    lim = c * np.sqrt(r) * (1 + 2 * j / r)
    x = np.max(np.abs(W) / (np.sqrt(r) * (1 + 2 * j / r)))
    # tail of the boundary crossing probability of the Wiener process
    p1 = min(1., 2 * (stats.norm.sf(3 * x) + np.exp(-4 * x * x) * stats.norm.cdf(x)))
    Q = np.cumsum(u ** 2) / np.sum(u ** 2)
    hq = r / 2 - 1
    g = np.sqrt(hq) + .12 + .11 / np.sqrt(hq)
    cq = stats.kstwobign.isf(level) / g
    dq = np.max(np.abs(Q - j / r))
    p2 = float(stats.kstwobign.sf(dq * g))
    O = np.cumsum(m.e) / np.sqrt(m.ssr / m.df * m.n)
    p3 = float(stats.kstwobign.sf(np.max(np.abs(O))))
    return dict(start=a, W=W, lim=lim, stat=x, p=p1, Q=Q, mid=j / r, cq=cq, statq=dq, pq=p2, O=O, statO=float(np.max(np.abs(O))), pO=p3, limO={.01: 1.63, .05: 1.36, .1: 1.22}[level], B=B, SE=SE, w=w)


_LC = {1: (.353, .470, .748), 2: (.610, .749, 1.07), 3: (.846, 1.01, 1.35), 4: (1.07, 1.24, 1.60), 5: (1.28, 1.47, 1.88), 6: (1.49, 1.68, 2.12), 7: (1.69, 1.90, 2.35), 8: (1.89, 2.11, 2.59), 9: (2.10, 2.32, 2.82), 10: (2.29, 2.54, 3.05), 11: (2.49, 2.75, 3.27), 12: (2.69, 2.96, 3.51), 13: (2.89, 3.15, 3.69), 14: (3.08, 3.34, 3.90), 15: (3.26, 3.54, 4.07), 16: (3.46, 3.75, 4.30), 17: (3.64, 3.95, 4.51), 18: (3.83, 4.14, 4.73), 19: (4.03, 4.33, 4.92), 20: (4.22, 4.52, 5.13)}


def hansen(m):
    """Parameter stability of Hansen (1992): each coefficient, the variance, and all together. Critical values at 10, 5 and 1%."""
    f = np.column_stack([m.Z * m.e[:, None], m.e ** 2 - m.ssr / m.n])
    f = f / np.sqrt((f ** 2).sum(0))
    S = np.cumsum(f, 0)
    V = f.T @ f
    ind = (S ** 2).sum(0) / (m.n * np.diag(V))
    joint = float(np.einsum("ti,ij,tj->", S, np.linalg.pinv(V), S) / m.n)
    return ind, joint, _LC.get(m.k + 1), _LC[1]


def supf(m, trim=.15, B=1000, seed=1, idx=None):
    """Chow statistics at every date and the supremum, average and exponential tests; p-values with the fixed-regressor wild bootstrap of Hansen (2000)."""
    n, k = m.n, m.k
    s = np.abs(m.Z).max(0)
    Z = m.Z / s
    J = list(range(k)) if idx is None else list(idx)
    q = len(J)
    lo, hi = max(int(np.ceil(trim * n)), q + 2), min(int((1 - trim) * n), n - q - 2)
    if hi <= lo or n - k - q < 5:
        return None
    M = np.linalg.qr(Z)[0]
    Q = []
    for t in range(lo, hi):
        D = np.zeros((n, q))
        D[t:] = Z[t:][:, J]
        D = D - M @ (M.T @ D)
        a, r = np.linalg.qr(D)
        d = np.abs(np.diag(r))
        Q.append(a if d.min() > 1e-8 else a[:, d > 1e-8])
    rng = np.random.default_rng(seed)
    E = np.column_stack([m.e, m.e[:, None] * rng.standard_normal((n, B))])
    E = E - M @ (M.T @ E)
    ss = (E ** 2).sum(0)
    G = np.array([((a.T @ E) ** 2).sum(0) for a in Q])
    F = (G / q) / ((ss - G) / (n - k - q))
    st_ = lambda F: np.array([F.max(0), F.mean(0), np.log(np.mean(np.exp(np.minimum(F * q / 2, 600)), 0))])
    A = st_(F)
    p = (A[:, 1:] >= A[:, :1]).mean(1)
    i = int(F[:, 0].argmax())
    pt = stats.f.sf(F[:, 0], q, n - k - q)
    return dict(F=F[:, 0], at=np.arange(lo, hi), sup=A[0, 0], ave=A[1, 0], exp=A[2, 0], p=p, date=lo + i, cv=np.quantile(A[0, 1:], .95), chow=pt[i], q=q, df=n - k - q)


def chow(m, t):
    """Chow test at a known date (first period of the second regime), and the predictive version."""
    n, k = m.n, m.k
    r2, _ = rss(m.y[t:], m.Z[t:])
    r1, _ = rss(m.y[:t], m.Z[:t])
    out = {}
    if t > k and n - t > k:
        F = (m.ssr - r1 - r2) / k / ((r1 + r2) / (n - 2 * k))
        out["Chow, two regimes"] = (F, k, n - 2 * k, stats.f.sf(F, k, n - 2 * k))
    if t > k:
        F = (m.ssr - r1) / (n - t) / (r1 / (t - k))
        out["Chow, forecast"] = (F, n - t, t - k, stats.f.sf(F, n - t, t - k))
    return out


def rolling(m, w):
    n, k = m.n, m.k
    B, SE = np.full((n, k), np.nan), np.full((n, k), np.nan)
    for t in range(w, n + 1):
        Z, y = m.Z[t - w:t], m.y[t - w:t]
        s = np.abs(Z).max(0)
        s[s == 0] = 1
        P = np.linalg.pinv((Z / s).T @ (Z / s))
        b = P @ ((Z / s).T @ y)
        e = y - Z / s @ b
        B[t - 1] = b / s
        SE[t - 1] = np.sqrt(np.maximum(np.diag(P), 0) * (e @ e) / max(w - k, 1)) / s
    return B, SE
