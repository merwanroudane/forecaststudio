"""X-11 type adjustment, complex smoothing, TBATS, local trends, growth curves, grey models, intermittent demand, robust and quantile smoothing.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from numba import njit
from scipy import optimize, special, stats
from .base import ModelError
from .fc import B, F, Fc, I, L, S, method
from .smooth import SIMO, _sd, _tab


# ==================================================================== X-11 type seasonal adjustment
def _hend(m):
    """Henderson weights of length 2m + 1."""
    n = m + 2
    i = np.arange(-m, m + 1.)
    w = 315 * ((n - 1) ** 2 - i ** 2) * (n ** 2 - i ** 2) * ((n + 1) ** 2 - i ** 2) * (3 * n ** 2 - 16 - 11 * i ** 2) / (8 * n * (n ** 2 - 1) * (4 * n ** 2 - 1) * (4 * n ** 2 - 9) * (4 * n ** 2 - 25))
    return w / w.sum()


def _ma(x, w):
    """Weighted average; at the ends the weights that fall outside are given to the rest after a local line."""
    n, k = len(x), len(w) // 2
    if n <= 2 * k:
        w = w[k - (n - 1) // 2:k + (n - 1) // 2 + 1]
        w, k = w / w.sum(), len(w) // 2
    q = min(max(k, 4), n)
    t = np.arange(q)
    a = np.polyval(np.polyfit(t, x[:q], 1), np.arange(-k, 0))
    b = np.polyval(np.polyfit(t, x[-q:], 1), np.arange(q, q + k))
    return np.convolve(np.r_[a, x, b], w[::-1], "valid")


def x11(y, s, mult=True, hend=0):
    y = np.asarray(y, float)
    z = np.log(y) if mult else y
    n = len(z)
    w0 = np.r_[.5, np.ones(s - 1), .5] / s if s % 2 == 0 else np.ones(s) / s

    def seas(d, w):
        S_ = np.empty(n)
        for j in range(s):
            q = np.arange(j, n, s)
            S_[q] = _ma(d[q], w) if len(q) > 2 else d[q].mean()
        return S_ - _ma(S_, w0)

    def clean(e):
        sg = np.std(e) + 1e-300
        for _ in range(3):
            sg = np.std(e[np.abs(e) <= 2.5 * sg]) + 1e-300
        return np.clip((2.5 - np.abs(e) / sg), 0, 1)
    t = _ma(z, w0)
    w33, w35 = np.convolve(np.ones(3) / 3, np.ones(3) / 3), np.convolve(np.ones(3) / 3, np.ones(5) / 5)
    zz = z
    for _ in range(2):
        d = zz - t
        S1 = seas(d, w33)
        g = clean(d - S1)
        d = d * g + S1 * (1 - g)
        S1 = seas(d, w33)
        t = _ma(z - S1, _hend((hend or (13 if s == 12 else 5 if s == 4 else 9)) // 2))
        d = z - t
        S2 = seas(d, w35)
        g = clean(d - S2)
        zz = (d * g + S2 * (1 - g)) + t
        S2 = seas(zz - t, w35)
        t = _ma(zz - S2, _hend((hend or (13 if s == 12 else 5 if s == 4 else 9)) // 2))
    r = z - t - S2
    b = np.exp if mult else (lambda v: v)
    return b(t), {s: b(S2)}, b(r)


# ==================================================================== complex exponential smoothing
@njit(cache=True)
def _ces(y, s, kind, a0, a1, b0, b1, X0, H):
    """kind: 0 none, 1 simple season, 2 partial, 3 full. States: (level, potential) by season."""
    n = len(y)
    f, e = np.empty(n), np.empty(n)
    l, c = X0[0], X0[1]
    m = s
    L_, C_, S_ = X0[2:2 + m].copy(), X0[2 + m:2 + 2 * m].copy(), X0[2 + 2 * m:2 + 3 * m].copy()
    for i in range(n):
        k = i % m
        if kind == 1:
            mu = L_[k]
        elif kind == 3:
            mu = l + L_[k]
        elif kind == 2:
            mu = l + S_[k]
        else:
            mu = l
        f[i] = mu
        u = y[i] - mu
        e[i] = u
        if kind == 1:
            x, z = L_[k], C_[k]
            L_[k] = x - (1 - a1) * z + (a0 - a1) * u
            C_[k] = x + (1 - a0) * z + (a0 + a1) * u
        else:
            x, z = l, c
            l = x - (1 - a1) * z + (a0 - a1) * u
            c = x + (1 - a0) * z + (a0 + a1) * u
            if kind == 2:
                S_[k] += b0 * u
            elif kind == 3:
                x, z = L_[k], C_[k]
                L_[k] = x - (1 - b1) * z + (b0 - b1) * u
                C_[k] = x + (1 - b0) * z + (b0 + b1) * u
    X = np.empty(2 + 3 * m)
    X[0], X[1] = l, c
    X[2:2 + m], X[2 + m:2 + 2 * m], X[2 + 2 * m:] = L_, C_, S_
    out = np.empty(H)
    for h in range(H):
        k = (n + h) % m
        if kind == 1:
            x, z = L_[k], C_[k]
            out[h] = x
            L_[k], C_[k] = x - (1 - a1) * z, x + (1 - a0) * z
        else:
            out[h] = l + (S_[k] if kind == 2 else L_[k] if kind == 3 else 0.)
            l, c = l - (1 - a1) * c, l + (1 - a0) * c
            if kind == 3:
                x, z = L_[k], C_[k]
                L_[k], C_[k] = x - (1 - b1) * z, x + (1 - b0) * z
    return f, e, X, out


class Ces:
    def __init__(self, y, s, kind):
        n = len(y)
        self.y, self.kind = y, kind
        self.s = s = s if kind else 1
        sd = y.std() + 1e-12
        m0 = y[:max(min(n // 2, 2 * s), 4)].mean()
        from .fc import classical
        sea = classical(y, s, False) if kind and n >= 2 * s + 2 else np.zeros(s)
        X0 = np.zeros(2 + 3 * s)
        X0[0], X0[1] = m0, m0 / 1.1
        X0[2:2 + s] = m0 + sea if kind == 1 else sea if kind == 3 else 0
        X0[2 + s:2 + 2 * s] = X0[2:2 + s] / 1.1
        X0[2 + 2 * s:] = sea
        ns = {0: 0, 1: 2 * s, 2: s, 3: 2 * s}[kind]
        nb = {0: 0, 1: 0, 2: 1, 3: 2}[kind]
        nl = 0 if kind == 1 else 2

        def par(v):
            X = X0.copy()
            j = 2 + nb
            if nl:
                X[:2] += sd * v[j:j + 2]
                j += 2
            if kind in (1, 3):
                X[2:2 + 2 * s] += sd * v[j:j + 2 * s]
            elif kind == 2:
                X[2 + 2 * s:] += sd * v[j:j + s]
            return v[0], v[1], (v[2] if nb else 0.), (v[3] if nb == 2 else 0.), X

        def stab(a, b):                                      # the discounted transition must die out
            M = np.array([[1 - (a - b), -(1 - b)], [1 - (a + b), 1 - a]])
            return np.abs(np.linalg.eigvals(M)).max()

        def obj(v):
            a0, a1, b0, b1, X = par(v)
            p = 0.
            q = stab(a0, a1)
            if kind == 3:
                q = max(q, stab(b0, b1))
            if kind == 2 and not 0 <= b0 <= 1:
                p += 10 + abs(b0)
            if q >= .9999:
                p += 10 + q
            if p:
                return 50 + p + np.log(sd ** 2)
            e = _ces(y, s, kind, a0, a1, b0, b1, X, 0)[1]
            r = e @ e / n
            return np.log(r) if np.isfinite(r) and r > 0 else 1e10
        best = None
        for g in ((1.3, 1.), (1.9, 1.01), (1., 1.)):
            v = np.r_[g, [.1] if nb == 1 else [1.3, 1.] if nb == 2 else [], np.zeros(nl + ns)]
            r = optimize.minimize(obj, v, method="L-BFGS-B", options=dict(maxiter=200, maxfun=12000))
            if len(v) < 6:
                r2 = optimize.minimize(obj, r.x, method="Nelder-Mead", options=dict(maxiter=800, fatol=1e-9, xatol=1e-6))
                r = r2 if r2.fun <= r.fun else r
            if best is None or r.fun < best.fun:
                best = r
            if ns > 24:
                break
        if best.fun > 40:
            raise ModelError("Complex smoothing did not converge.")
        self.p = par(best.x)
        self.f, self.e, self.X, _ = _ces(y, s, kind, *self.p, 0)
        self.k = len(v) + 1
        s2 = self.e @ self.e / n
        self.ll = -.5 * n * (np.log(2 * np.pi * s2) + 1)
        self.aicc = -2 * self.ll + 2 * self.k + 2 * self.k * (self.k + 1) / max(n - self.k - 1, .5)
        self.bic = -2 * self.ll + self.k * np.log(n)
        self.aic = -2 * self.ll + 2 * self.k
        self.s2 = self.e @ self.e / max(n - self.k, 1)

    def ahead(self, H, N=0, rng=None, boot=False):
        n = len(self.y)
        z = _ces(self.y, self.s, self.kind, *self.p, H)[3]
        if not N:
            return z, None
        # responses to a shock: the difference between two futures
        sh = n % self.s
        X = np.concatenate([self.X[:2]] + [np.roll(self.X[2 + i * self.s:2 + (i + 1) * self.s], -sh) for i in range(3)])
        g = lambda u: (lambda q: np.r_[q[0], _ces(np.array([q[0] + u]), self.s, self.kind, *self.p[:4], X.copy(), H - 1)[3]] if H > 1 else q[:1] + 0)(z)
        w = g(1.) - g(0.)
        w[0] = 1.
        E = rng.choice(self.e - self.e.mean(), (N, H)) if boot else rng.normal(0, np.sqrt(self.s2), (N, H))
        return z, z + np.column_stack([E[:, :h + 1] @ w[:h + 1][::-1] for h in range(H)])


CK = {"0": "None", "1": "Simple", "2": "Partial", "3": "Full"}


@method("ces", "Complex exponential smoothing", "adv1", [S("sea", "Season", {"Z": "Automatic"} | CK)] + SIMO, ref="Svetunkov, Kourentzes and Ord (2022)", pk="smooth::ces, auto.ces; statsforecast::AutoCES", desc="Level and an information potential in one complex number; covers stationary and trending series", when="It is not clear whether the series is stationary or trending.", slow=2,
        steps=["Write level and potential as a complex state.", "Estimate the complex weight and the first states.", "Choose the type of season by AICc."], eq="ŷ_{t+1} + iê = (α₀+iα₁)(y_t+ie_t) + (1−α₀+i−iα₁)(ŷ_t+iê_t)", can=dict(season=1), minn=10)
def f_ces(y, H, d, o):
    ok = d.s > 1 and len(y) > 2 * d.s + 4 and d.s <= 24
    K = ([0, 1, 2, 3] if ok else [0]) if o["sea"] == "Z" else [int(o["sea"]) if ok else 0]
    if o["sea"] == "Z" and len(y) < 4 * d.s + 8:
        K = [k for k in K if k in (0, 2)]
    R = []
    for i, k in enumerate(K):
        try:
            R.append(Ces(y, d.s, k))
        except (ModelError, np.linalg.LinAlgError):
            pass
        d.cb((i + 1) / len(K))
    if not R:
        raise ModelError("Complex smoothing could not be estimated for this series.")
    m = min(R, key=lambda r: r.aicc)
    f, P = m.ahead(H, int(o["sim"]), d.rng(), o["boot"])
    a = m.p
    pt = [_tab(["α₀", "α₁"] + (["β₀"] if m.kind >= 2 else []) + (["β₁"] if m.kind == 3 else []), a[:2 + (m.kind == 2) + 2 * (m.kind == 3)], "Complex smoothing weights", "α₁ near 1 means that the information potential matters little.")]
    if len(R) > 1:
        pt.append(("table", pd.DataFrame([{"Season": CK[str(r.kind)], "AICc": r.aicc, "BIC": r.bic, "One-step RMSE": np.sqrt(np.mean(r.e ** 2))} for r in sorted(R, key=lambda r: r.aicc)]), "Types of season", "The first row is used."))
    return Fc(f, paths=P, fit=m.f, k=m.k, label=f"season: {CK[str(m.kind)].lower()}", parts=pt, ll=m.ll)


# ==================================================================== BATS and TBATS
@njit(cache=True)
def _tb(y, Fm, g, w, x0):
    n, m = len(y), len(x0)
    x = x0.copy()
    e = np.empty(n)
    for t in range(n):
        v = 0.
        for i in range(m):
            v += w[i] * x[i]
        e[t] = y[t] - v
        z = np.zeros(m)
        for i in range(m):
            for j in range(m):
                if Fm[i, j] != 0:
                    z[i] += Fm[i, j] * x[j]
            z[i] += g[i] * e[t]
        x = z
    return e, x


class Tbats:
    def __init__(self, y, per, K, trend, damp, p, q, lam):
        self.lam, self.per, self.K, self.y0 = lam, per, K, y
        self.trend, self.damp, self.p, self.q = trend, damp, p, q
        z = np.log(y) if lam == 0 else y if lam is None else (y ** lam - 1) / lam
        n = len(z)
        self.z = z
        ns = [2 * k for k in K]
        self.ms = m = 1 + trend + sum(ns) + p + q
        self.nt = ntheta = 1 + trend + damp + 2 * len(K) + p + q

        def mats(v):
            a, j = v[0], 1
            b = v[j] if trend else 0.
            j += trend
            ph = v[j] if damp else 1.
            j += damp
            g1 = v[j:j + 2 * len(K)]
            j += 2 * len(K)
            ar, ma = v[j:j + p], v[j + p:j + p + q]
            Fm, g, w = np.zeros((m, m)), np.zeros(m), np.zeros(m)
            i0 = 1 + trend
            ia = m - p - q
            Fm[0, 0] = 1
            w[0], g[0] = 1, a
            if trend:
                Fm[0, 1], Fm[1, 1], w[1], g[1] = ph, ph, ph, b
            i = i0
            for q_, (s, k) in enumerate(zip(per, K)):
                for h in range(1, k + 1):
                    c, si = np.cos(2 * np.pi * h / s), np.sin(2 * np.pi * h / s)
                    A = i + h - 1
                    B_ = A + k
                    Fm[A, A], Fm[A, B_], Fm[B_, A], Fm[B_, B_] = c, si, -si, c
                    w[A] = 1                                  # the forecast uses the season of the coming period
                    g[A], g[B_] = g1[2 * q_], g1[2 * q_ + 1]
                i += 2 * k
            if p + q:
                u = np.r_[ar, ma]
                w[ia:] = u
                for r_ in range(ia):
                    Fm[r_, ia:] = g[r_] * u
                if p:
                    Fm[ia, ia:] = u
                    g[ia] = 1
                    for r_ in range(1, p):
                        Fm[ia + r_, ia + r_ - 1] = 1
                if q:
                    g[ia + p] = 1
                    for r_ in range(1, q):
                        Fm[ia + p + r_, ia + p + r_ - 1] = 1
            # the observation reads the state after the move
            return Fm, g, w
        self.mats = mats

        def seed(v):
            """First states by least squares on the errors they cause."""
            Fm, g, w = mats(v)
            e, _ = _tb(z, Fm, g, w, np.zeros(m))
            D = Fm - np.outer(g, w)
            mm = m - p - q
            W = np.empty((n, m))
            r_ = w.copy()
            for t in range(n):
                W[t] = r_
                r_ = r_ @ D
            if not np.isfinite(W).all() or np.abs(W).max() > 1e6:
                return None
            x0 = np.zeros(m)
            x0[:mm] = np.linalg.lstsq(W[:, :mm], e, rcond=None)[0]
            return Fm, g, w, x0, D

        jac = 0. if lam is None else 2 * (lam - 1) * np.log(y).sum()

        def obj(v):
            r = seed(v)
            if r is None or (damp and not .8 <= v[1 + trend] <= 1) or np.abs(np.linalg.eigvals(r[4])).max() > 1.005:
                return 1e10
            if p and np.abs(np.roots(np.r_[1, -v[ntheta - p - q:ntheta - q or None]])).max(initial=0) >= .995:
                return 1e10
            e, _ = _tb(z, *r[:4])
            s = e @ e
            return n * np.log(s) - jac if np.isfinite(s) and s > 0 else 1e10
        v = np.r_[.09, [.05] * trend, [.98] * damp, [.001, .001] * len(K), np.zeros(p + q)]
        r = optimize.minimize(obj, v, method="Nelder-Mead", options=dict(maxiter=120 * len(v), xatol=1e-4, fatol=1e-3, initial_simplex=np.vstack([v, v + np.diag(np.r_[.1, [.03] * trend, [-.05] * damp, [.01] * (2 * len(K)), [.2] * (p + q)])])))
        if r.fun >= 1e9:
            raise ModelError("TBATS did not converge.")
        self.v = r.x
        self.Fm, self.g, self.w, self.x0, _ = seed(r.x)
        self.e, self.x = _tb(z, self.Fm, self.g, self.w, self.x0)
        self.k = ntheta + m - p - q + (lam not in (None,)) + 1
        self.aic = r.fun + 2 * self.k
        self.s2 = self.e @ self.e / n

    def back(self, z):
        return z if self.lam is None else np.exp(z) if self.lam == 0 else np.maximum(self.lam * z + 1, 1e-12) ** (1 / self.lam)

    def ahead(self, H, N, rng, boot):
        f, c, x = np.empty(H), np.ones(H), self.x
        G = self.g
        for h in range(H):
            f[h] = self.w @ x
            x = self.Fm @ x
            if h + 1 < H:
                c[h + 1] = self.w @ G
                G = self.Fm @ G
        E = rng.choice(self.e, (N, H)) if boot else rng.normal(0, np.sqrt(self.s2), (N, H))
        return self.back(f), self.back(f + np.column_stack([E[:, :h + 1] @ c[:h + 1][::-1] for h in range(H)]))

    def states(self):
        n = len(self.z)
        X = np.empty((n, self.ms))
        x = self.x0.copy()
        for t in range(n):
            X[t] = x
            x = self.Fm @ x + self.g * self.e[t]
        return X


@method("tbats", "TBATS", "adv1", [L("per", "Season lengths", "", "Empty uses the season above; several and non-whole seasons are allowed, for example 7, 365.25"), I("K", "Fourier pairs", 0, 0, 12, "0 chooses the number"), S("bc", "Box-Cox", {"auto": "Tried", "y": "Yes", "n": "No"}), S("tr", "Trend", {"auto": "Tried", "y": "Yes", "d": "Damped", "n": "No"}), B("arma", "ARMA errors", True, quick=False)] + SIMO, ref="De Livera, Hyndman and Snyder (2011)", pk="forecast::tbats; statsforecast::AutoTBATS; tbats", desc="Box-Cox, damped trend, ARMA errors and trigonometric seasons of any length",
        when="Several seasons, long seasons, or seasons that are not whole numbers.", steps=["Choose the waves of each season.", "Compare models with and without Box-Cox, trend and damping by AIC.", "Fit ARMA errors to the residuals and keep them when AIC falls."], eq="y^(ω) = ℓ + φb + Σ s^(i) + d,  d ~ ARMA", can=dict(season=1, vol=0), slow=2, minn=16)
def f_tbats(y, H, d, o):
    try:
        per = [float(a) for a in o["per"].split(",") if a.strip()] or ([float(d.s)] if d.s > 1 else [])
    except ValueError:
        raise ModelError("Season lengths: write numbers with commas.")
    per = [s for s in per if 1 < s < len(y) / 1.8]
    if len(y) > 1500:
        raise ModelError("TBATS is limited to 1500 periods here. Choose a shorter sample.")
    pos = (y > 0).all()
    from .fc import guerrero
    n = len(y)
    z = np.log(y) if pos and o["bc"] != "n" else y
    K = []
    x = z - np.polyval(np.polyfit(np.arange(n), z, min(3, n // 10)), np.arange(n))
    for s in per:                                            # waves added while a regression criterion falls
        top = int((s - 1) // 2)
        if o["K"]:
            K.append(max(1, min(o["K"], top)))
            continue
        best = (np.inf, 1)
        for k in range(1, max(1, min(top, 8, n // 8)) + 1):
            t = np.arange(n)
            X = np.column_stack([np.ones(n)] + [g(2 * np.pi * h * t / s) for h in range(1, k + 1) for g in (np.sin, np.cos)])
            e = x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
            q = n * np.log(e @ e) + 2 * (2 * k + 1) * n / max(n - 2 * k - 2, 1)
            if q < best[0]:
                best = (q, k)
        K.append(best[1])
    L_ = {"auto": [None, guerrero(y, d.s)] if pos else [None], "y": [guerrero(y, d.s)] if pos else [None], "n": [None]}[o["bc"]]
    L_ = [None if l is None else 0. if abs(l) < .05 else float(np.clip(l, 0, 1)) for l in L_]
    T_ = {"auto": [(0, 0), (1, 0), (1, 1)], "y": [(1, 0)], "d": [(1, 1)], "n": [(0, 0)]}[o["tr"]]
    R, bad = [], 0
    G = [(l, t) for l in dict.fromkeys(L_) for t in T_]
    for i, (l, t) in enumerate(G):
        try:
            R.append(Tbats(y, per, K, *t, 0, 0, l))
        except (ModelError, np.linalg.LinAlgError):
            bad += 1
        d.cb(.8 * (i + 1) / len(G))
    if not R:
        raise ModelError("TBATS could not be estimated for this series.")
    m = min(R, key=lambda r: r.aic)
    if o["arma"]:
        from .arima import auto
        try:
            a = auto(m.e, 1, d=0, mxp=3, mxq=3, allowmean=False)[0]
            p, q = a.order[0], a.order[2]
            if p + q:
                r = Tbats(y, per, K, m.trend, m.damp, p, q, m.lam)
                R.append(r)
                m = min(m, r, key=lambda r: r.aic)
        except (ModelError, np.linalg.LinAlgError):
            pass
    f, P = m.ahead(H, int(o["sim"]), d.rng(), o["boot"])
    nm = lambda r: f"TBATS({'1' if r.lam is None else f'{r.lam:.2f}'}, {{{r.p},{r.q}}}, {'-' if not r.trend else '1' if not r.damp else f'{r.v[1 + r.trend]:.2f}'}, {{{', '.join(f'<{s:g},{k}>' for s, k in zip(per, K))}}})"
    X = m.states()
    c = {"Level": X[:, 0]} | ({"Slope": X[:, 1]} if m.trend else {})
    i = 1 + m.trend
    for s, k in zip(per, K):
        c[f"Season of {s:g}"] = X[:, i:i + k].sum(1)
        i += 2 * k
    pt = [("comp", c, "States of the model"), ("table", pd.DataFrame([{"Model": nm(r), "AIC": r.aic} for r in sorted(R, key=lambda r: r.aic)]), "Models that were tried", "Box-Cox parameter, ARMA orders, damping, and season with its number of waves.")]
    return Fc(f, paths=P, fit=m.back(m.z - m.e), k=m.k, label=nm(m), parts=pt)


# ==================================================================== growth curves (traditional nonlinear)
CUR = {
    "log3": ("Logistic", lambda t, p: p[0] / (1 + np.exp(-p[1] * (t - p[2]))), 3), "gomp": ("Gompertz", lambda t, p: p[0] * np.exp(-np.exp(-p[1] * (t - p[2]))), 3),
    "bert": ("Von Bertalanffy", lambda t, p: p[0] * (1 - np.exp(-np.abs(p[1]) * (t - p[2]))), 3), "rich": ("Richards", lambda t, p: p[0] * (1 + np.abs(p[3]) * np.exp(-p[1] * (t - p[2]))) ** (-1 / max(abs(p[3]), 1e-3)), 4),
    "log4": ("Logistic with a floor", lambda t, p: p[3] + (p[0] - p[3]) / (1 + np.exp(-p[1] * (t - p[2]))), 4), "weib": ("Weibull", lambda t, p: p[0] * (1 - np.exp(-(np.maximum(t + 1, 1e-9) / abs(p[2])) ** abs(p[1]))), 3),
    "exp": ("Exponential", lambda t, p: p[0] * np.exp(p[1] * t), 2), "mexp": ("Modified exponential", lambda t, p: p[0] - p[2] * np.exp(-abs(p[1]) * t), 3), "pow": ("Power", lambda t, p: p[0] * (t + 1) ** p[1], 2),
    "hill": ("Hill", lambda t, p: p[0] * (t + 1) ** abs(p[1]) / (abs(p[2]) ** abs(p[1]) + (t + 1) ** abs(p[1])), 3), "scur": ("S-curve", lambda t, p: np.exp(p[0] + p[1] / (t + 1)), 2)}


def growth(y, k, cap=None):
    n = len(y)
    t = np.arange(n, dtype=float)
    f = CUR[k][1]
    m, sl = y.max(), (y[-1] - y[0]) / n
    A = [cap] if cap else [1.05 * m, 1.5 * m, 3 * m]
    G = []
    for a in A:
        if k in ("log3", "gomp", "bert", "rich", "log4"):
            for r in (.02, .08, .3):
                for c in (0., n / 2, n):
                    G.append([a, r, c if k != "bert" else -c / 4] + ([1.] if k == "rich" else [y.min()] if k == "log4" else []))
        elif k == "weib":
            G += [[a, 1.5, c] for c in (n / 2, n, 2 * n)]
        elif k == "mexp":
            G += [[a, r, a - y[0]] for r in (.01, .05, .2)]
        elif k == "hill":
            G += [[a, h, c] for h in (1., 2.) for c in (n / 2, n, 2 * n)]
        elif k == "exp":
            G += [[y[0] or 1., r] for r in (.005, .03, -.02)]
        elif k == "pow":
            G += [[y[0] or 1., r] for r in (.1, .5, -.1)]
        else:
            G += [[np.log(max(m, 1e-9)), -r] for r in (1., 5.)]
    best = None
    sc = y.std() + 1e-12
    for g in G:
        g = np.array(g, float)
        h = (lambda p: (f(t, np.r_[cap, p]) - y) / sc) if cap and k not in ("exp", "pow", "scur") else (lambda p: (f(t, p) - y) / sc)
        x0 = g[1:] if cap and k not in ("exp", "pow", "scur") else g
        try:
            r = optimize.least_squares(h, x0, x_scale=np.maximum(np.abs(x0), 1e-3), max_nfev=400)
        except (ValueError, FloatingPointError):
            continue
        if np.isfinite(r.cost) and (best is None or r.cost < best[0]):
            best = (r.cost, np.r_[cap, r.x] if len(x0) < len(g) else r.x, r.jac * sc)
    if best is None:
        raise ModelError(f"The {CUR[k][0]} curve could not be fitted.")
    return best


@method("growth", "Growth curves", "nl1", [S("cur", "Curve", {"auto": "Best by AICc"} | {k: v[0] for k, v in CUR.items()}), F("cap", "Known saturation level (0: estimated)", 0., 0.), B("ar", "Autoregressive error", True)], ref="Meade and Islam (2006)", pk="growthcurver, drc; scipy", desc="Logistic, Gompertz, Bertalanffy, Richards, Weibull and other curves with saturation", when="Diffusion of technology, population, epidemics, resource use: growth that slows down.",
        steps=["Fit each curve by nonlinear least squares from many starting points.", "Choose by AICc.", "Model what is left as an AR(1).", "The band adds the uncertainty of the coefficients."], eq="y_t = K / (1 + e^{−r(t−t₀)}) + u_t", can=dict(nonlin=1), sens=("cur", ["log3", "gomp", "exp", "bert"]), minn=8)
def f_growth(y, H, d, o):
    n = len(y)
    ks = [k for k in CUR if CUR[k][2] < n - 3 and not (k == "scur" and (y <= 0).any())] if o["cur"] == "auto" else [o["cur"]]
    R = []
    for i, k in enumerate(ks):
        try:
            c, p, J = growth(y, k, o["cap"] or None)
        except ModelError:
            continue
        e = y - CUR[k][1](np.arange(n, dtype=float), p)
        q = len(p) + 1
        R.append((n * np.log(e @ e / n) + 2 * q + 2 * q * (q + 1) / max(n - q - 1, 1), k, p, e, J))
        d.cb((i + 1) / len(ks))
    if not R:
        raise ModelError("No growth curve could be fitted to this series.")
    R.sort(key=lambda r: r[0])
    a, k, p, e, J = R[0]
    t = np.arange(n + H, dtype=float)
    g = CUR[k][1](t, p)
    rho = float(np.clip(e[1:] @ e[:-1] / max(e[:-1] @ e[:-1], 1e-300), -.98, .98)) if o["ar"] else 0.
    u = e[1:] - rho * e[:-1]
    s2 = u @ u / max(n - len(p) - 1, 1)
    h = np.arange(1, H + 1)
    eps = np.maximum(np.abs(p), 1e-4) * 1e-5
    G = np.column_stack([(CUR[k][1](t, p + eps[j] * (np.arange(len(p)) == j)) - g) / eps[j] for j in range(len(p))])
    C = np.linalg.pinv(G[:n].T @ G[:n]) * s2 * ((1 + rho) / max(1 - rho, .05) if rho > 0 else 1)
    v = s2 * (np.cumsum(rho ** (2 * np.arange(H))) if rho else np.ones(H)) + np.einsum("ij,jk,ik->i", G[n:], C, G[n:])
    fit = g[:n] + np.r_[np.nan, rho * e[:-1]] if rho else g[:n]
    nm = ["Saturation level", "Rate", "Midpoint"] if CUR[k][2] >= 3 and k not in ("scur",) else ["Coefficient 1", "Coefficient 2"]
    nm = nm + [f"Coefficient {i + 1}" for i in range(len(nm), len(p))]
    pt = [("coef", nm, p, np.sqrt(np.maximum(np.diag(C), 0)), f"{CUR[k][0]} curve", f"AR(1) of the error: {rho:.3f}."), ("table", pd.DataFrame([{"Curve": CUR[r[1]][0], "AICc": r[0], "RMSE inside the sample": np.sqrt(np.mean(r[3] ** 2)), "Value after 50 more periods": float(CUR[r[1]][1](np.array([n + 49.]), r[2])[0])} for r in R]), "Curves compared", "The long-run values show how much the choice of the curve matters."), ("lines", {"Series": y, "Curve": g[:n]}, "Series and curve", "")]
    return Fc(g[n:] + rho ** h * e[-1], sd=np.sqrt(v), fit=fit, k=len(p) + 1, label=CUR[k][0], parts=pt)


@method("bass", "Bass diffusion", "nl1", [S("data", "The series is", {"new": "New adopters per period", "cum": "Cumulative adopters"})], ref="Bass (1969); Srinivasan and Mason (1986)", pk="diffusion", desc="Innovators and imitators; the peak and the end of the diffusion", when="Sales of a new product, spread of a technology.", steps=["Nonlinear least squares on new adopters.", "Peak time and market size follow from the coefficients.", "Forecast until saturation."], eq="F(t) = (1 − e^{−(p+q)t}) / (1 + (q/p)e^{−(p+q)t})", can=dict(nonlin=1), minn=7)
def f_bass(y, H, d, o):
    x = np.diff(np.r_[0, y]) if o["data"] == "cum" else y
    n = len(x)
    if x.sum() <= 0:
        raise ModelError("The Bass model needs a series of adopters with a positive total.")
    Fd = lambda t, p, q: (1 - np.exp(-(p + q) * t)) / (1 + q / p * np.exp(-(p + q) * t))
    f = lambda v, t: np.exp(v[2]) * (Fd(t, np.exp(v[0]), np.exp(v[1])) - Fd(t - 1, np.exp(v[0]), np.exp(v[1])))
    t = np.arange(1., n + 1)
    best = None
    for p in (.001, .01, .03):
        for q in (.1, .3, .6):
            for m in (1.2, 2, 6):
                r = optimize.least_squares(lambda v: (f(v, t) - x) / x.std(), [np.log(p), np.log(q), np.log(m * x.sum())], max_nfev=300)
                if best is None or r.cost < best.cost:
                    best = r
    p, q, m = np.exp(best.x)
    tt = np.arange(1., n + H + 1)
    g = f(best.x, tt)
    e = x - g[:n]
    s = _sd(e, 3)
    G, cg = g[n:], np.cumsum(g)
    fit = g[:n] if o["data"] == "new" else np.r_[0, y[:-1]] + g[:n]
    mean = G if o["data"] == "new" else y[-1] + np.cumsum(G)
    pk_ = np.log(q / p) / (p + q) if q > p else 0.
    pt = [_tab(["p, innovation", "q, imitation", "Market size m", "Peak, period", "New adopters at the peak"], [p, q, m, pk_, m * (p + q) ** 2 / (4 * q) if q > p else g[0]], "Bass model"), ("lines", {"New adopters": x, "Model": g[:n]}, "Diffusion", "")]
    return Fc(mean, sd=np.full(H, s) if o["data"] == "new" else s * np.sqrt(np.arange(1, H + 1)), fit=fit, k=4, label=f"p = {p:.4f}, q = {q:.3f}", parts=pt)


# ==================================================================== grey models
@method("grey", "Grey models GM(1,1) and relatives", "nl1", [S("form", "Model", {"gm": "GM(1,1)", "dgm": "Discrete DGM(1,1)", "verh": "Grey Verhulst", "bern": "Nonlinear grey Bernoulli", "frac": "Fractional accumulation", "ngm": "With time term NGM(1,1,k)"}), I("win", "Last periods used", 0, 0, 200, "0 uses all"), B("mark", "Residual correction (Fourier)", False)], ref="Deng (1982); Xie and Liu (2009); Chen, Chen and Chen (2008); Wu et al. (2013)", pk="greyforecasting; grey", desc="Exponential growth estimated from accumulated sums; works with very few observations", when="Four to twenty observations of a smooth positive series.", pos=True, minn=4,
        steps=["Accumulate the series.", "Estimate the development coefficient a and the grey input b by least squares.", "Solve the equation and difference back.", "For the nonlinear forms, choose the power or the order of accumulation by the smallest percentage error."], eq="dx⁽¹⁾/dt + a x⁽¹⁾ = b", can=dict(nonlin=1), sens=("form", ["gm", "dgm", "bern", "frac"]))
def f_grey(y, H, d, o):
    N = len(y)
    x = y[-o["win"]:] if o["win"] >= 4 else y
    n = len(x)
    T = n + H
    k = np.arange(T, dtype=float)

    def acc(r, m):
        c = np.ones(m)
        for i in range(1, m):
            c[i] = c[i - 1] * (r + i - 1) / i
        return np.array([[c[i - j] if i >= j else 0 for j in range(m)] for i in range(m)])

    def solve(form, g=2., r=1.):
        X = acc(r, n) @ x
        z = .5 * (X[1:] + X[:-1])
        dX = np.diff(X)
        if form == "dgm":
            b = np.linalg.lstsq(np.column_stack([X[:-1], np.ones(n - 1)]), X[1:], rcond=None)[0]
            Z = [X[0]]
            for _ in range(T - 1):
                Z.append(b[0] * Z[-1] + b[1])
            return np.linalg.solve(acc(r, T), np.array(Z)), b
        if form == "ngm":
            b = np.linalg.lstsq(np.column_stack([-z, np.arange(1, n) + .5, np.ones(n - 1)]), dX, rcond=None)[0]
            Z, h = [X[0]], .02
            for t in range(1, T):
                v = Z[-1]
                for i in range(50):
                    v += h * (-b[0] * v + b[1] * (t + i * h) + b[2])
                Z.append(v)
            return np.linalg.solve(acc(r, T), np.array(Z)), b
        if form in ("verh", "bern"):
            b = np.linalg.lstsq(np.column_stack([-z, z ** g]), dX, rcond=None)[0]
            a, c = b
            v = (X[0] ** (1 - g) - c / a) * np.exp(-a * (1 - g) * k) + c / a
            Z = np.sign(v) * np.abs(v) ** (1 / (1 - g))
            return np.linalg.solve(acc(r, T), Z), b
        a, c = np.linalg.lstsq(np.column_stack([-z, np.ones(n - 1)]), dX, rcond=None)[0]
        Z = (X[0] - c / a) * np.exp(-a * k) + c / a if abs(a) > 1e-10 else X[0] + c * k
        return np.linalg.solve(acc(r, T), Z), np.array([a, c])
    er = lambda f: np.mean(np.abs(f[1:n] / x[1:] - 1)) if np.isfinite(f).all() else np.inf
    form, note, tune = o["form"], "", None
    if form == "verh":
        f, b = solve("verh", 2.)
    elif form == "bern":
        G = np.r_[np.linspace(-1.5, .95, 50), np.linspace(1.05, 3, 40)]
        E = [er(solve("bern", g)[0]) for g in G]
        tune = (G, np.array(E), "Power of the Bernoulli equation")
        g = G[int(np.argmin(E))]
        f, b = solve("bern", g)
        note = f"Power {g:.2f}. "
    elif form == "frac":
        G = np.linspace(.02, 1.5, 75)
        E = [er(solve("gm", 2., r)[0]) for r in G]
        tune = (G, np.array(E), "Order of accumulation")
        g = G[int(np.argmin(E))]
        f, b = solve("gm", 2., g)
        note = f"Order of accumulation {g:.2f}. "
    else:
        f, b = solve(form)
    if not np.isfinite(f).all():
        raise ModelError("This grey model has no finite solution for the series. Choose another form.")
    if o["mark"] and n > 8:
        e = x[1:] - f[1:n]
        t = np.arange(2, T + 1.)
        K = max(1, (n - 1) // 4)
        P = np.column_stack([np.ones(T - 1)] + [g(2 * np.pi * i * t / (n - 1)) for i in range(1, K + 1) for g in (np.cos, np.sin)])
        f = np.r_[f[0], f[1:] + P @ np.linalg.lstsq(P[:n - 1], e, rcond=None)[0]]
    e = x[1:] - f[1:n]
    C, pr = e.std() / x.std(), np.mean(np.abs(e - e.mean()) < .6745 * x.std())
    grade = "good" if C < .35 and pr > .95 else "qualified" if C < .5 and pr > .8 else "just acceptable" if C < .65 and pr > .7 else "not acceptable"
    lr = x[:-1] / x[1:]
    lo, hi = np.exp(-2 / (n + 1)), np.exp(2 / (n + 1))
    pt = [("table", pd.DataFrame([["Class ratios inside the admissible range", f"{np.mean((lr > lo) & (lr < hi)):.0%}", f"{lo:.3f} to {hi:.3f}"], ["Posterior ratio C", f"{C:.3f}", "below 0.35 good, below 0.65 acceptable"], ["Small error probability p", f"{pr:.3f}", "above 0.95 good, above 0.70 acceptable"], ["Mean absolute percentage error", f"{100 * er(f):.2f}%", "below 10% high accuracy"], ["Grade", grade, ""]], columns=["Check", "Value", "Guide"]), "Grey checks", note + "Coefficients: " + ", ".join(f"{v:.4g}" for v in b) + ".")]
    if tune:
        i = tune[1] < 3 * tune[1].min()
        pt.append(("line", tune[0][i], 100 * tune[1][i], "Percentage error inside the sample", tune[2], "MAPE, %"))
    return Fc(f[n:], sd=_sd(e, 2) * np.sqrt(np.arange(1, H + 1)), fit=np.r_[np.full(N - n + 1, np.nan), f[1:n]], k=3, parts=pt, label={"gm": "GM(1,1)", "dgm": "DGM(1,1)", "verh": "Verhulst", "bern": "Bernoulli", "frac": "fractional", "ngm": "NGM(1,1,k)"}[form])


# ==================================================================== intermittent demand
@njit(cache=True)
def _inter(y, a, b, kind):
    """kind 0 Croston, 1 SBA, 2 TSB. One-step forecasts and the last value."""
    n = len(y)
    f = np.empty(n)
    i0 = 0
    while i0 < n and y[i0] == 0:
        i0 += 1
    k = 0
    for i in range(n):
        k += y[i] != 0
    z, p, q = y[i0], n / max(k, 1), 1
    pr = k / n
    for i in range(n):
        f[i] = pr * z if kind == 2 else z / p * (1 - b / 2 if kind == 1 else 1.)
        if y[i] != 0:
            z += a * (y[i] - z)
            if kind == 2:
                pr += b * (1 - pr)
            else:
                p += b * (q - p)
                q = 1
        else:
            q += 1
            if kind == 2:
                pr -= b * pr
    return f, pr * z if kind == 2 else z / p * (1 - b / 2 if kind == 1 else 1.), z, pr if kind == 2 else 1 / p


@method("croston", "Intermittent demand: Croston, SBA, TSB, ADIDA, iMAPA", "nl1", [S("kind", "Method", {"cro": "Croston", "sba": "Syntetos-Boylan", "tsb": "Teunter-Syntetos-Babai", "adida": "ADIDA (aggregate and split)", "imapa": "iMAPA (several aggregations)", "wss": "Bootstrap of Willemain"}), S("opt", "Weights", {"est": "Estimated", "fix": "Both 0.1"})], ref="Croston (1972); Syntetos and Boylan (2005); Teunter, Syntetos and Babai (2011); Nikolopoulos et al. (2011); Petropoulos and Kourentzes (2015)", pk="tsintermittent; statsforecast; smooth", desc="Series with many zeros: size and interval of demand smoothed apart",
        when="Spare parts, rare sales, accidents: many zeros.", steps=["Split the series into sizes and intervals (or the probability of demand).", "Smooth each one.", "The forecast is demand per period; the band draws from past demand."], eq="ŷ = size / interval", can=dict(trend=0, zero=1), sens=("kind", ["cro", "sba", "tsb", "adida"]), minn=8)
def f_croston(y, H, d, o):
    if (y < 0).any() or (y != 0).sum() < 2:
        raise ModelError("Intermittent methods need a series without negative values and with at least two positive ones.")
    from .fceval import _ses
    k = o["kind"]
    n = len(y)
    r = d.rng()
    if k in ("adida", "imapa"):
        iv = np.diff(np.flatnonzero(np.r_[1, y != 0]))
        A = max(1, int(round(iv.mean())))
        out, L_ = [], range(A, A + 1) if k == "adida" else range(1, max(2, A + 1))
        for a in L_:
            m = n // a
            z = y[n - m * a:].reshape(m, a).sum(1)
            if m < 4:
                continue
            al = optimize.minimize_scalar(lambda q: np.mean((z[1:] - _ses(z, q)[0][:-1]) ** 2), bounds=(.01, .99), method="bounded").x if o["opt"] == "est" else .1
            out.append((a, _ses(z, al)[0][-1] / a, al))
        if not out:
            raise ModelError("The series is too short for these aggregations.")
        v = np.mean([q[1] for q in out])
        fit = None
        pt = [("table", pd.DataFrame(out, columns=["Periods per block", "Forecast per period", "Smoothing weight"]), "Levels of aggregation", "")]
    elif k == "wss":
        fit, v = None, y.mean()
        pt = []
    else:
        c = {"cro": 0, "sba": 1, "tsb": 2}[k]
        a, b = .1, .1
        if o["opt"] == "est":
            q = optimize.minimize(lambda q: np.mean((y - _inter(y, *(1 / (1 + np.exp(-q))), c)[0]) ** 2), [-2., -2.], method="Nelder-Mead", options=dict(maxiter=300))
            a, b = np.clip(1 / (1 + np.exp(-q.x)), .001, .999)
        fit, v, z, p = _inter(y, a, b, c)
        pt = [_tab(["Weight of the size", "Weight of the interval" if c < 2 else "Weight of the probability", "Size of demand", "Probability of demand"], [a, b, z, p])]
    # futures: a two-state chain for zero or not, sizes drawn from the past with jitter
    s = (y != 0).astype(int)
    P1 = [(((s[:-1] == j) & (s[1:] == 1)).sum() + .5) / ((s[:-1] == j).sum() + 1) for j in (0, 1)]
    z = y[y != 0]
    st = np.full(1000, s[-1])
    P = np.empty((1000, H))
    for h in range(H):
        st = (r.random(1000) < np.where(st == 1, P1[1], P1[0])).astype(int)
        q = r.choice(z, 1000)
        q = np.maximum(1 if (z == np.round(z)).all() else 0, q + r.standard_normal(1000) * np.sqrt(q))
        P[:, h] = st * (np.round(q) if (z == np.round(z)).all() else q)
    if k == "wss":
        mean = P.mean(0)
    else:
        mean = np.full(H, v)
        P = P * (v / max(P.mean(), 1e-12)) if P.mean() > 0 else P
    ad, cv = n / max((y != 0).sum(), 1), (z.std() / z.mean()) ** 2
    ty = ("smooth" if cv < .49 else "erratic") if ad < 1.32 else ("intermittent" if cv < .49 else "lumpy")
    pt.insert(0, ("table", pd.DataFrame([["Average interval between demands", f"{ad:.2f}"], ["Squared variation of the sizes", f"{cv:.2f}"], ["Type of demand", ty], ["Share of zeros", f"{np.mean(y == 0):.0%}"]], columns=["Feature", "Value"]), "Type of the series (Syntetos, Boylan and Croston 2005)", "Smooth or erratic: ordinary methods. Intermittent or lumpy: the methods of this page."))
    return Fc(mean, paths=P, fit=fit, k=2, label=f"{ty} demand", parts=pt)
