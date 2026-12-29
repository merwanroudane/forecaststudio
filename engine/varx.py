"""Error-correction systems with exogenous I(1) series: rank tests in the five deterministic cases, restrictions on the short run,
structural long-run relations, tests of weak exogeneity, and the complete system for responses and forecasts.

Pesaran, Shin and Smith (2000); Pesaran and Shin (2002); Pesaran (2015, chapters 22 to 24).
Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import copy
import math
import os
import re
import numpy as np
from scipy import optimize, stats
from . import joh as J, vsys as V
from .base import ModelError, CHI2, syminv
from .cbreak import pjit, prange
from .nbx import ca

CASES = {1: "I: no intercepts, no trends", 2: "II: intercepts inside the relations, no trends", 3: "III: free intercepts, no trends", 4: "IV: free intercepts, trends inside the relations", 5: "V: free intercepts and free trends"}
BOOT = {"iid": "Resampled periods", "m2": "Resampled after removing the correlation", "par": "Normal errors", "rade": "Wild, signs", "norm": "Wild, normal", "mam": "Wild, Mammen"}
_T = None


def table(case, stat, level, q, k):
    """Published critical value (Pesaran, Shin and Smith 2000, tables 6a to 6e). q: n - r, 1 to 12; k: exogenous series, 0 to 5.
    One cell (case IV, largest eigenvalue, 10%, n - r = 3, k = 0) is the simulated 23.1: the printed 27.1 lies above the 5% value."""
    global _T
    if _T is None:
        _T = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "pss.npy"))
    if not (1 <= q <= 12 and 0 <= k <= 5) or level not in (.05, .1):
        return np.nan
    return float(_T[case - 1, {"trace": 0, "max": 1}[stat], {.05: 0, .1: 1}[level], q - 1, k])


# ================================================================ null distributions (theorems 4.1 and 4.2)
@pjit
def _null(T, q, k, Q, R, B, seed, lim):
    """Trace and largest eigenvalue; lim: the limit form with a known unit variance (equation B.1), else the likelihood ratio in samples of T. q: endogenous common trends, k: exogenous random walks. Q: basis of the free terms, R: terms inside the relations."""
    out = np.empty((B, 2))
    m, c = q + k, R.shape[1]
    for b in prange(B):
        np.random.seed(seed + b)
        D, L = np.empty((T, q)), np.empty((T, m + c))
        for j in range(m):
            a = 0.
            for t in range(T):
                e = np.random.randn()
                L[t, j] = a
                a += e
                if j < q:
                    D[t, j] = e
        for j in range(c):
            L[:, m + j] = R[:, j]
        D, L = J._pur(D, Q), J._pur(L, Q)
        P = np.linalg.solve(np.linalg.cholesky(L.T @ L), L.T @ D)
        if lim:
            z = np.linalg.eigvalsh(np.ascontiguousarray(P.T) @ P)[::-1]
            out[b, 0], out[b, 1] = z.sum(), z[0]
            continue
        C = np.linalg.cholesky(D.T @ D)
        P = np.linalg.solve(C, np.ascontiguousarray(P.T))
        z = np.linalg.eigvalsh(P @ np.ascontiguousarray(P.T))[::-1]
        s = 0.
        for i in range(q):
            s -= np.log(1 - min(max(z[i], 0.), 1 - 1e-12))
        out[b, 0], out[b, 1] = T * s, -T * np.log(1 - min(max(z[0], 0.), 1 - 1e-12))
    return out


def null(n, k, case, T=500, B=5000, seed=1, lim=None):
    """Draws of (trace, largest eigenvalue) for n - r = 1..n. T: 500 with the limit form as in the published tables, or the number of periods of the sample."""
    lim = T == 500 if lim is None else lim
    U, R = J.dterms(T, case)
    if case == 4:
        R = R - R.mean(0)
    Q = np.ascontiguousarray(np.linalg.qr(U)[0]) if U.shape[1] else np.zeros((T, 0))
    return {q: _null(T, q, k, Q, np.ascontiguousarray(R / np.abs(R).max(0) * math.sqrt(T)) if R.shape[1] else np.zeros((T, 0)), B, seed + 7919 * q, lim) for q in range(1, n + 1)}


# ================================================================ the conditional model
def _lagd(A, j):
    d = np.vstack([np.full(A.shape[1], np.nan), np.diff(A, axis=0)])
    return d if j == 0 else np.vstack([np.full((j, A.shape[1]), np.nan), d[:-j]])


class Cond:
    """dY_t = free terms + L dX_t + short run + a b'(Y, X, term)_{t-1} + u_t. p, q: lags of the levels of Y and X. mask (n, number of short-run regressors): False = coefficient fixed at zero; sr: how the short run is estimated before the rank tests, sur or ols (equation by equation)."""

    def __init__(s, Y, X, p, q, case, D=None, mask=None, start=None, names=None, sr="sur"):
        s.Y, s.X, s.p, s.q, s.case, s.D, s.mask, s.sr = Y, X, p, q, case, D, mask, sr
        T, n = Y.shape
        k = X.shape[1]
        s.T, s.n, s.k, s.m = T, n, k, n + k
        s.m0 = m0 = max(p, q, start or 0)
        s.N = names or [f"y{i + 1}" for i in range(n)] + [f"x{i + 1}" for i in range(k)]
        U, R = J.dterms(T, case)
        Z = np.column_stack([Y, X])
        s.dY = _lagd(Y, 0)[m0:]
        L = np.column_stack([np.vstack([np.full(s.m, np.nan), Z[:-1]]), R])
        s.L, s.U = L[m0:], U[m0:]
        W, s.wn, s.wk = [], [], []
        if D is not None and D.shape[1]:
            W.append(D)
            s.wn += [f"Fixed {i + 1}" for i in range(D.shape[1])]
            s.wk += [("d", i, 0) for i in range(D.shape[1])]
        for j in range(max(p, q)):
            if j and j < p:
                W.append(_lagd(Y, j))
                s.wn += [f"Δ{a}, lag {j}" for a in s.N[:n]]
                s.wk += [("y", i, j) for i in range(n)]
            if j < q and k:
                W.append(_lagd(X, j))
                s.wn += [f"Δ{a}" + (f", lag {j}" if j else "") for a in s.N[n:]]
                s.wk += [("x", i, j) for i in range(k)]
        s.W = np.column_stack(W)[m0:] if W else np.zeros((T - m0, 0))
        s.nn = len(s.dY)
        s.rn = s.N + (["Constant"] if case == 2 else ["Trend"] if case == 4 else [])
        s.full = mask is None or bool(np.all(mask))
        need = s.U.shape[1] + s.W.shape[1] + s.L.shape[1]
        if s.nn < need + 6:
            raise ModelError(f"Only {s.nn} usable periods for {need} coefficients in each equation. Use fewer lags or fewer series.")
        if s.full:
            s.Ps = None
            s.R0, s.R1 = (J.purge(a, np.column_stack([s.U, s.W])) for a in (s.dY, s.L))
        else:
            s._short()
        s._rank()

    # ---- moments
    def _short(s):
        s.Ps = s._sur([s.L], most=1 if s.sr == "sur" else 0)[2]
        s._syn()

    def _syn(s):
        s.R0, s.R1 = (J.purge(a, s.U) for a in (s.dY - s.W @ s.Ps.T, s.L))

    def _rank(s):
        s.lam, s.Vec, s.S00, s.S11, s.S10 = J.rrr(s.R0, s.R1)
        s.lam = s.lam[:s.n]
        l = np.log(1 - s.lam)
        s.trace, s.max = -s.nn * np.cumsum(l[::-1])[::-1], -s.nn * l
        s.l0 = -s.nn / 2 * (s.n * (1 + math.log(2 * math.pi)) + np.linalg.slogdet(s.S00)[1])
        s.ll = s.l0 - s.nn / 2 * np.r_[0, np.cumsum(l)]

    def as_joh(s):
        """The dictionary used by the tests of engine.joh (all levels count as series there)."""
        return dict(lam=s.lam, V=s.Vec, S00=s.S00, S11=s.S11, S10=s.S10, n=s.nn, m=s.n, L=s.L, R0=s.R0, R1=s.R1)

    # ---- seemingly unrelated regressions with equation-specific regressors
    def _sur(s, extra, tol=1e-9, most=1):
        """extra: list of blocks without restrictions. Returns coefficients of the extra block, of the free terms and of the short run, residuals, covariance of the coefficients, columns."""
        H = np.column_stack([s.U, s.W] + list(extra))
        u, w = s.U.shape[1], s.W.shape[1]
        sc = np.sqrt((H ** 2).mean(0))
        sc[sc == 0] = 1
        H = H / sc
        mk = np.ones((s.n, w), bool) if s.mask is None else np.asarray(s.mask, bool)
        C = [np.r_[np.arange(u), u + np.flatnonzero(mk[i]), np.arange(u + w, H.shape[1])] for i in range(s.n)]
        B = np.zeros((s.n, H.shape[1]))
        for i, c in enumerate(C):
            B[i, c] = np.linalg.lstsq(H[:, c], s.dY[:, i], rcond=None)[0]
        G, HY = H.T @ H, H.T @ s.dY
        last, Vc = np.inf, None
        at = np.concatenate([i * H.shape[1] + c for i, c in enumerate(C)])
        for it in range(most):
            E = s.dY - H @ B.T
            Om = E.T @ E / s.nn
            ld = np.linalg.slogdet(Om)[1]
            if abs(last - ld) < tol:
                break
            last = ld
            Oi = np.linalg.inv(Om)
            M = np.kron(Oi, G)[np.ix_(at, at)]
            y = (HY @ Oi).T.ravel()[at]
            Vc = np.linalg.inv(M)
            B = np.zeros(s.n * H.shape[1])
            B[at] = Vc @ y
            B = B.reshape(s.n, -1)
        E = s.dY - H @ B.T
        if Vc is None:
            return B[:, u + w:] / sc[u + w:], B[:, :u] / sc[:u], (B / sc)[:, u:u + w], E, None
        se = np.zeros(s.n * H.shape[1])
        se[at] = np.sqrt(np.diag(Vc))
        F = np.zeros((s.n * H.shape[1],) * 2)
        F[np.ix_(at, at)] = Vc
        sg = np.tile(1 / sc, s.n)
        B, se = B / sc, se.reshape(s.n, -1) / sc
        return B[:, u + w:], B[:, :u], B[:, u:u + w], E, dict(B=B, se=se, V=F * np.outer(sg, sg), H=H * sc, C=C)

    # ---- estimates for a given b
    def johansen(s, r, norm=None):
        """Vectors for the largest eigenvalues, normalised on the series norm."""
        if not r:
            return np.zeros((s.L.shape[1], 0))
        b = s.Vec[:, :r]
        norm = list(range(r)) if norm is None else list(norm)
        if np.linalg.cond(b[norm]) > 1e10:
            raise ModelError("The relations cannot be normalised on these series. Choose others.")
        return b @ np.linalg.inv(b[norm])

    def loglik(s, b):
        if not b.shape[1]:
            return s.l0
        A = s.S11 - s.S10 @ np.linalg.solve(s.S00, s.S10.T)
        return s.l0 - s.nn / 2 * (np.linalg.slogdet(b.T @ A @ b)[1] - np.linalg.slogdet(b.T @ s.S11 @ b)[1])

    def model(s, b):
        """Speeds of adjustment, free terms and short run given the relations b, with standard errors."""
        r = b.shape[1]
        ec = s.L @ b
        if s.full:
            H = np.column_stack([s.U, s.W, ec])
            sc = np.sqrt((H ** 2).mean(0))
            sc[sc == 0] = 1
            P = syminv((H / sc).T @ (H / sc)) / np.outer(sc, sc)
            B = (np.linalg.lstsq(H / sc, s.dY, rcond=None)[0] / sc[:, None]).T
            E = s.dY - H @ B.T
            df = s.nn - H.shape[1]
            Om = E.T @ E / df
            f = dict(B=B, se=np.sqrt(np.outer(np.diag(Om), np.diag(P))), V=np.kron(Om, P), H=H, C=[np.arange(H.shape[1])] * s.n)
            u, w = s.U.shape[1], s.W.shape[1]
            a, c, ps = B[:, u + w:], B[:, :u], B[:, u:u + w]
        else:
            a, c, ps, E, f = s._sur([ec], most=60)
            df = s.nn - max(len(x) for x in f["C"])
        sg = E.T @ E / s.nn
        ll = -s.nn / 2 * (s.n * (1 + math.log(2 * math.pi)) + np.linalg.slogdet(sg)[1])
        u, w = s.U.shape[1], s.W.shape[1]
        return dict(a=a, c=c, psi=ps, E=E, Sml=sg, S=E.T @ E / df, df=df, f=f, ec=ec, b=b, r=r, sea=f["se"][:, u + w:], sepsi=f["se"][:, u:u + w], sec=f["se"][:, :u], ll=ll,
                    npar=sum(len(x) for x in f["C"]), H=f["H"])

    def polish(s, r, tol=1e-8, most=200):
        """Maximum likelihood with restrictions on the short run: relations and short run in turn, for rank r. Changes the moments of this object."""
        if s.full or not r:
            return s
        t = copy.copy(s)
        last = -np.inf
        for _ in range(most):
            m = t.model(t.Vec[:, :r])
            t.Ps = m["psi"]
            t._syn()
            t._rank()
            if m["ll"] - last < tol:
                break
            last = m["ll"]
        return t

    # ---- standard errors of the relations
    def seb(s, b, H, how="observed"):
        """Standard errors of vec(b) = h + H f (one column of b after the other). observed: from the second derivatives of the likelihood, as in the paper; expected: from their limit."""
        P, r = b.shape
        if not H.shape[1]:
            return np.zeros(b.shape), np.zeros((P * r, P * r))
        d = np.tile(np.sqrt(np.diag(s.S11)), r)
        Hs = np.linalg.qr(H * d[:, None])[0]
        D = np.sqrt(np.diag(s.S11))
        if how == "observed":
            A = (s.S11 - s.S10 @ np.linalg.solve(s.S00, s.S10.T)) / np.outer(D, D)
            B = s.S11 / np.outer(D, D)
            v0 = b.ravel(order="F") * d

            def g(x):
                q = (v0 + Hs @ x).reshape(P, r, order="F")
                Aq, Bq = A @ q, B @ q
                return s.nn * (Hs.T @ (Aq @ np.linalg.inv(q.T @ Aq) - Bq @ np.linalg.inv(q.T @ Bq)).ravel(order="F"))
            e = 1e-5 * np.abs(v0).max()
            I = np.array([(g(e * z) - g(-e * z)) / (2 * e) for z in np.eye(Hs.shape[1])])
            I = (I + I.T) / 2
            if np.linalg.eigvalsh(I)[0] <= 0:
                how = "expected"
        if how != "observed":
            m = s.model(b)
            I = Hs.T @ np.kron(m["a"].T @ np.linalg.solve(m["S"], m["a"]), s.nn * s.S11 / np.outer(D, D)) @ Hs
        Vc = Hs @ np.linalg.pinv(I) @ Hs.T / np.outer(d, d)
        return np.sqrt(np.maximum(np.diag(Vc), 0)).reshape(b.shape, order="F"), Vc


# ================================================================ long-run structural modelling
def space(R, c):
    """vec(b) = h + H f for the restrictions R vec(b) = c."""
    R, c = np.atleast_2d(R).astype(float), np.asarray(c, float)
    h = np.linalg.lstsq(R, c, rcond=None)[0]
    if np.abs(R @ h - c).max() > 1e-8 * (1 + np.abs(c).max()):
        raise ModelError("The restrictions contradict one another.")
    u, s, v = np.linalg.svd(R)
    rk = int((s > 1e-10 * s[0]).sum())
    return h, v[rk:].T, rk


def identified(R, b, r):
    """Rank of R (I kron b); the relations are identified when it equals r squared."""
    s = np.linalg.svd(np.atleast_2d(R) @ np.kron(np.eye(r), b / np.maximum(np.abs(b).max(0), 1e-300)), compute_uv=False)
    return int((s > 1e-7 * max(s[0], 1e-300)).sum())


def lrsm(c, r, R, v, b0=None, starts=6, seed=1):
    """Maximum likelihood of the relations under R vec(b) = v (Pesaran and Shin 2002)."""
    P = c.L.shape[1]
    d = np.sqrt(np.diag(c.S11))                              # every level in standard deviations
    A = (c.S11 - c.S10 @ np.linalg.solve(c.S00, c.S10.T)) / np.outer(d, d)
    B = c.S11 / np.outer(d, d)
    dd = np.tile(d, r)
    h, H, rk = space(R, v)
    hs, Hs = h * dd, H * dd[:, None]
    if H.shape[1]:
        Hq, Rq = np.linalg.qr(Hs)
    V0 = c.Vec[:, :r]

    def f(x):
        b = (hs + Hq @ x).reshape(P, r, order="F")
        Ab, Bb = A @ b, B @ b
        G1, G2 = b.T @ Ab, b.T @ Bb
        s1, l1 = np.linalg.slogdet(G1)
        s2, l2 = np.linalg.slogdet(G2)
        if s1 <= 0 or s2 <= 0 or not np.isfinite(l1 + l2) or np.linalg.cond(G2) > 1e14:
            return 1e4, np.zeros(len(x))
        g = 2 * (Ab @ np.linalg.inv(G1) - Bb @ np.linalg.inv(G2))
        return l1 - l2, Hq.T @ g.ravel(order="F")
    if not H.shape[1]:
        b = h.reshape(P, r, order="F")
        if np.linalg.matrix_rank(b) < r:
            raise ModelError("The restrictions make the relations dependent on one another.")
        return dict(b=b, ll=c.loglik(b), rank=rk, H=np.zeros((P * r, 0)), g=0.)
    rng = np.random.default_rng(seed)
    best = None
    K0 = np.linalg.lstsq(np.atleast_2d(R) @ np.kron(np.eye(r), V0), np.asarray(v, float), rcond=None)[0].reshape(r, r, order="F")
    st = [(V0 @ K0).ravel(order="F") * dd]
    if b0 is not None:
        st.insert(0, b0.ravel(order="F") * dd)
    for i in range(starts + len(st)):
        z = st[i] if i < len(st) else st[0] + rng.standard_normal(P * r) * np.abs(hs + st[0]).mean() * .5 * (1 + i / 4)
        x = Hq.T @ (z - hs)
        o = optimize.minimize(f, x, jac=True, method="BFGS", options=dict(gtol=1e-9, maxiter=2000))
        if best is None or o.fun < best.fun - 1e-9:
            best = o
        if starts and i >= 2 and best is not None and best.fun - o.fun > -1e-9 and i >= 3:
            break
    x = best.x                                                # a few Newton steps with numerical second derivatives
    for _ in range(8):
        g = f(x)[1]
        if np.abs(g).max() < 1e-11:
            break
        e = 1e-5 * (1 + np.abs(x))
        Q = np.array([(f(x + e[j] * np.eye(len(x))[j])[1] - f(x - e[j] * np.eye(len(x))[j])[1]) / (2 * e[j]) for j in range(len(x))])
        try:
            y = x - np.linalg.solve((Q + Q.T) / 2, g)
        except np.linalg.LinAlgError:
            break
        if f(y)[0] <= f(x)[0] + 1e-13:
            x = y
        else:
            break
    b = ((hs + Hq @ x) / dd).reshape(P, r, order="F")
    if best.fun >= 1e4:
        raise ModelError("No relations satisfy these restrictions. Check that no relation is a copy of another.")
    return dict(b=b, ll=c.loglik(b), rank=rk, H=H, g=float(np.abs(f(x)[1]).max()))


def exact(P, r, norm):
    """Restrictions that make the relations unique: the identity matrix on the series norm."""
    R, v = np.zeros((r * r, P * r)), np.zeros(r * r)
    for j in range(r):
        for i, q in enumerate(norm):
            R[j * r + i, j * P + q], v[j * r + i] = 1, i == j
    return R, v


def parse(text, names, r, norm):
    """Restrictions typed by the reader, "1: a = 1, b = -1; 2: c + d = 0", as R vec(b) = v. A relation without a value different from zero is normalised on its series of norm."""
    P = len(names)
    R, v, seen = [], [], {}
    order = sorted(range(P), key=lambda i: -len(names[i]))

    def side(u):
        w, c = np.zeros(P), 0.
        for i in order:
            u = re.sub(r"(?<![\w])" + re.escape(names[i]) + r"(?![\w])", f"\x01{i}\x02", u, flags=re.I)
        u = u.replace(" ", "").replace("−", "-").replace("*", "")
        for t in re.findall(r"[+-]?[^+-]+", u):
            m = re.fullmatch(r"([+-]?)(\d*\.?\d*)(?:\x01(\d+)\x02)?", t)
            if not m or not (m[2] or m[3]):
                raise ModelError(f"“{re.sub(chr(1) + '([0-9]+)' + chr(2), lambda q: names[int(q[1])], t)}” was not understood. Use the names of the series, for example: 1: {names[0]} = 1, {names[-1]} = 0.")
            a = (-1 if m[1] == "-" else 1) * (float(m[2]) if m[2] else 1.)
            if m[3]:
                w[int(m[3])] += a
            else:
                c += a
        return w, c
    for part in [a for a in text.split(";") if a.strip()]:
        j, z, b = part.partition(":")
        if not z:
            j, b = "1", part
        try:
            j = int(j)
        except ValueError:
            raise ModelError(f"Start each relation with its number and a colon, for example: 1: {names[0]} = 1.") from None
        if not 1 <= j <= r:
            raise ModelError(f"Restrictions were typed for relation {j}, but the model has {r} relation{'s' if r != 1 else ''}.")
        for q in [a for a in b.split(",") if a.strip()]:
            e = q.split("=")
            if len(e) != 2:
                raise ModelError(f"“{q.strip()}” needs one equals sign.")
            (w1, c1), (w2, c2) = side(e[0]), side(e[1])
            w = w1 - w2
            if not w.any():
                raise ModelError(f"“{q.strip()}” names no series.")
            g = np.zeros(P * r)
            g[(j - 1) * P:j * P] = w
            R.append(g)
            v.append(c2 - c1)
            seen[j - 1] = seen.get(j - 1, False) or abs(c2 - c1) > 0
    for j in range(r):
        if not seen.get(j):
            g = np.zeros(P * r)
            g[j * P + norm[j]] = 1
            R.append(g)
            v.append(1.)
    return np.array(R), np.array(v)


def estimate(c, r, R=None, v=None, norm=None, b0=None, starts=6, most=60):
    """Relations, speeds and short run for rank r: exactly identified on norm, or under R vec(b) = v. Returns the object with its moments at the estimates and a dictionary."""
    P = c.L.shape[1]
    norm = list(range(r)) if norm is None else list(norm)
    if r == 0:
        m = c.model(np.zeros((P, 0)))
        return c, dict(m, seb=np.zeros((P, 0)), Vb=np.zeros((0, 0)), over=0, norm=[], H=np.zeros((0, 0)))
    t = c if c.full else c.polish(r)
    if R is None:
        b = t.johansen(r, norm)
        R0, v0 = exact(P, r, norm)
        H, rk = space(R0, v0)[1:]
    else:
        last = -np.inf
        for _ in range(1 if c.full else most):
            q = lrsm(t, r, R, v, b0, starts if b0 is None else 0)
            b = b0 = q["b"]
            if c.full:
                break
            m = t.model(b)
            if m["ll"] - last < 1e-7:
                break
            last = m["ll"]
            t = copy.copy(t)
            t.Ps = m["psi"]
            t._syn()
            t._rank()
        H, rk = q["H"], q["rank"]
        k = identified(R, b, r)
        if k < r * r:
            raise ModelError(f"These restrictions do not identify the relations: {r * r} independent ones are needed, spread over the relations, and only {k} count. Add zeros or fixed values.")
    m = t.model(b)
    se, Vb = t.seb(b, H)
    return t, dict(m, seb=se, Vb=Vb, over=rk - r * r, norm=norm, H=H)


def small(B, case, k, lev=.05):
    """Behaviour of the rank tests in samples like this one, from the draws of bootrank(every=True): share of rejections of each null at the published value, and share of samples in which each rank is chosen."""
    n = len(B)
    cv = {a: np.array([table(case, a, lev, n - j, k) for j in range(n)]) for a in ("trace", "max")}
    out = []
    for q in B:
        for a, D in (("trace", q["S"]), ("max", q["X"])):
            rej = D > cv[a]
            pk = np.where(rej.all(1), n, (~rej).argmax(1))
            out.append(dict(true=q["r"], stat=a, rej=rej.mean(0), pick=np.array([(pk == j).mean() for j in range(n + 1)])))
    return out


# ================================================================ tests
def ranktab(c, A, S=None, corr=False):
    """Rank tests against the published values and simulated distributions. A: null(T=500); S: null(T of the sample)."""
    f = (c.nn - c.n * max(c.p, c.q)) / c.nn if corr else 1.
    if f <= 0:
        raise ModelError("Too few periods for the small-sample correction with these lags.")
    out = []
    for r in range(c.n):
        q = c.n - r
        d = dict(r=r, lam=c.lam[r], trace=f * c.trace[r], max=f * c.max[r])
        for j, a in enumerate(("trace", "max")):
            d["t5" + a], d["t10" + a] = table(c.case, a, .05, q, c.k), table(c.case, a, .1, q, c.k)
            for nm, D in (("p", A), ("s", S)):
                if D is not None:
                    x = D[q][:, j]
                    d[nm + a] = (1 + (x >= d[a]).sum()) / (1 + len(x))
                    d[nm + "cv" + a] = np.quantile(x, [.9, .95, .99])
        out.append(d)
    return out


def pick(tab, a="trace", key="p", lev=.05):
    for q in tab:
        if q[key + a] > lev:
            return q["r"]
    return len(tab)


def chi(s, df):
    return max(float(s), 0.), int(df), float(CHI2.sf(max(s, 0.), df)) if df else np.nan


def cases(Y, X, p, q, D=None, mask=None, start=None):
    """Log-likelihoods of the five cases for every rank and the tests between them (theorems 4.3 to 4.6)."""
    C = {c: Cond(Y, X, p, q, c, D, mask, start) for c in range(1, 6)}
    n, m = Y.shape[1], Y.shape[1] + X.shape[1]
    ll = np.array([C[c].ll for c in range(1, 6)])
    ns = C[1].W.shape[1] * n if mask is None else int(np.sum(mask))
    r = np.arange(n + 1)
    np_ = np.array([ns + n * u + n * r + (m + t) * r - r * r for u, t in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 0))])
    T = C[1].nn
    t = []
    for i in range(n + 1):
        t.append(dict(r=i, cotrend=chi(2 * (ll[3, i] - ll[2, i]), i), noint=chi(2 * (ll[1, i] - ll[0, i]), i), trendin=chi(2 * (ll[4, i] - ll[3, i]), n - i), intin=chi(2 * (ll[2, i] - ll[1, i]), n - i)))
    return dict(ll=ll, npar=np_, aic=ll - np_, sbc=ll - np_ / 2 * math.log(T), hq=ll - np_ * math.log(math.log(T)), tests=t, C=C)


def lagtab(Y, X, D, case, pmax, qmax):
    """Conditional systems in levels with p lags of Y and q lags of X (and the current X), on one sample."""
    T, n = Y.shape
    k = X.shape[1]
    U, R = J.dterms(T, case)
    F = np.column_stack([U, R] + ([D] if D is not None else []))
    m0 = max(pmax, qmax)
    lg = lambda A, j: np.vstack([np.full((j, A.shape[1]), np.nan), A[:T - j]]) if j else A
    out = []
    for p in range(1, pmax + 1):
        for q in range(1 if k else 0, qmax + 1 if k else 1):
            H = np.column_stack([F] + [lg(Y, j) for j in range(1, p + 1)] + ([lg(X, j) for j in range(q + 1)] if k else []))[m0:]
            N, w = H.shape
            if N < w + n + 2:
                continue
            s = np.sqrt((H ** 2).mean(0))
            s[s == 0] = 1
            e = Y[m0:] - H / s @ np.linalg.lstsq(H / s, Y[m0:], rcond=None)[0]
            ld = np.linalg.slogdet(e.T @ e / N)[1]
            ll = -N / 2 * (n * (1 + math.log(2 * math.pi)) + ld)
            g = w * n
            out.append(dict(p=p, q=q, ll=ll, np=g, aic=ll - g, sbc=ll - g / 2 * math.log(N), hq=ll - g * math.log(math.log(N)), w=w, N=N, ld=ld))
    if not out:
        raise ModelError("Too few periods for these lags. Lower the largest lags.")
    a = max(out, key=lambda d: (d["np"]))
    for d in out:                                            # against the largest system, plain and with the small-sample correction
        df = a["np"] - d["np"]
        d["lr"], d["df"] = 2 * (a["ll"] - d["ll"]), df
        d["plr"] = float(CHI2.sf(d["lr"], df)) if df else np.nan
        d["lrc"] = (a["N"] - a["w"]) / a["N"] * d["lr"]
        d["plrc"] = float(CHI2.sf(d["lrc"], df)) if df else np.nan
    return out


def marginal(c, s, D=None, own="all", trend=False):
    """Equations of the exogenous series in changes, with s - 1 lagged changes."""
    Z = np.column_stack([c.Y, c.X])
    m0 = max(c.m0, s)
    U = [np.ones(c.T)] * (c.case >= 3) + [np.arange(1., c.T + 1)] * trend
    G = [("c", 0, 0)] * (c.case >= 3) + [("t", 0, 0)] * trend
    if D is not None and D.shape[1]:
        U += list(D.T)
        G += [("d", i, 0) for i in range(D.shape[1])]
    for j in range(1, s):
        if own != "none":
            v = _lagd(Z, j)
            for i in range(c.m):
                if own == "all" or i >= c.n:
                    U.append(v[:, i])
                    G.append(("z", i, j))
    H = np.column_stack(U)[m0:] if U else np.zeros((c.T - m0, 0))
    dX = _lagd(c.X, 0)[m0:]
    return dX, H, G, m0


def exog(c, b, s, D=None, trend=False, A=None, own="all"):
    """Weak exogeneity: the exogenous series are not cointegrated among themselves (theorems 4.7, 4.8) and do not react to the relations (theorem 4.9). Also whether they react to lagged changes of the endogenous series."""
    dX, H, G, m0 = marginal(c, s, D, own, trend)
    N, k, r = len(dX), c.k, b.shape[1]
    if N < H.shape[1] + k + c.L.shape[1] + 3:
        raise ModelError("Too few periods for the tests of the exogenous series. Use fewer lags.")
    out = {}
    # first part
    t = np.arange(1., c.T + 1)
    R = {2: [np.ones(c.T)], 4: [t]}.get(c.case, [])
    L = np.column_stack([np.vstack([np.full(k, np.nan), c.X[:-1]])] + R)[m0:]
    K = np.column_stack([H, t[m0:]]) if c.case == 5 and not trend else H
    lam = J.rrr(J.purge(dX, K), J.purge(L, K))[0][:k]
    l = np.log(1 - lam)
    tr, mx = -N * np.cumsum(l[::-1])[::-1], -N * l
    out["sub"] = []
    for i in range(k):
        q = k - i
        d = dict(r=i, lam=lam[i], trace=tr[i], max=mx[i])
        for j, a in enumerate(("trace", "max")):
            d["t5" + a], d["t10" + a] = table(c.case, a, .05, q, 0), table(c.case, a, .1, q, 0)
            if A is not None:
                d["p" + a] = (1 + (A[q][:, j] >= d[a]).sum()) / (1 + len(A[q]))
        out["sub"].append(d)
    # second part
    ec = (c.L @ b)[m0 - c.m0:]
    e0, e1 = J.purge(dX, H), J.purge(dX, np.column_stack([H, ec])) if r else J.purge(dX, H)
    lr = N * (np.linalg.slogdet(e0.T @ e0)[1] - np.linalg.slogdet(e1.T @ e1)[1])
    out["lr"] = chi(lr, k * r)
    H1 = np.column_stack([H, ec])
    P = syminv(H1.T @ H1)
    B = P @ H1.T @ dX
    df = N - H1.shape[1]
    s2 = (e1 ** 2).sum(0) / df
    out["a"], out["sea"], out["df"] = B[H.shape[1]:].T, np.sqrt(np.outer(s2, np.diag(P)[H.shape[1]:])), df
    out["F"] = [(((e0[:, j] ** 2).sum() - (e1[:, j] ** 2).sum()) / r / s2[j], r, df, float(stats.f.sf(((e0[:, j] ** 2).sum() - (e1[:, j] ** 2).sum()) / r / s2[j], r, df))) if r else None for j in range(k)]
    # lagged changes of the endogenous series
    y = [i for i, g in enumerate(G) if g[0] == "z" and g[1] < c.n]
    if y:
        o = [i for i in range(H.shape[1]) if i not in y]
        e2 = J.purge(dX, H[:, o])
        out["gc"] = chi(N * (np.linalg.slogdet(e2.T @ e2)[1] - np.linalg.slogdet(e0.T @ e0)[1]), k * len(y))
        both = np.linalg.slogdet(e2.T @ e2)[1] - np.linalg.slogdet(e1.T @ e1)[1]
        out["strong"] = chi(N * both, k * (len(y) + r))
        d0 = N - H.shape[1]
        out["gcF"] = [(f := ((e2[:, j] ** 2).sum() - (e0[:, j] ** 2).sum()) / len(y) / ((e0[:, j] ** 2).sum() / d0), len(y), d0, float(stats.f.sf(f, len(y), d0))) for j in range(k)]
    return out


def eqtests(c, m, h=4):
    """The checks of each equation reported by the authors: serial correlation, functional form, normality, changing variance (Lagrange multiplier form), and the F forms."""
    out = []
    for i in range(c.n):
        H, e = m["f"]["H"][:, m["f"]["C"][i]], m["E"][:, i]
        s = np.sqrt((H ** 2).mean(0))
        s[s == 0] = 1
        H = H / s
        if np.linalg.matrix_rank(np.column_stack([H, np.ones(len(e))])) > H.shape[1] and abs(e.mean()) < 1e-10:
            pass
        N, w = H.shape
        y = c.dY[:, i]
        fit = y - e

        def lm(A, F=True):
            u0 = J.purge(e[:, None], H)[:, 0]
            u = J.purge(u0[:, None], np.column_stack([H, A]))[:, 0]
            q = A.shape[1]
            v = N * (1 - u @ u / (u0 @ u0))
            f = ((u0 @ u0 - u @ u) / q) / (u @ u / (N - w - q))
            return v, q, float(CHI2.sf(v, q)), f, float(stats.f.sf(f, q, N - w - q))
        A = np.column_stack([np.r_[np.zeros(j), e[:-j]] for j in range(1, h + 1)])
        q = e ** 2
        g = np.column_stack([np.ones(N), fit ** 2])
        u = J.purge(q[:, None], g)[:, 0]
        r2 = 1 - u @ u / ((q - q.mean()) ** 2).sum()
        jb = stats.jarque_bera(e)
        tss = ((y - y.mean()) ** 2).sum()
        a = J.purge(q[h:, None], np.column_stack([np.ones(N - h)] + [q[h - j:N - j] for j in range(1, h + 1)]))[:, 0]
        ar = (N - h) * (1 - a @ a / ((q[h:] - q[h:].mean()) ** 2).sum())
        out.append(dict(r2=1 - e @ e / tss, r2a=1 - (e @ e / (N - w)) / (tss / (N - 1)), s=math.sqrt(e @ e / (N - w)), sc=lm(A), ff=lm((fit ** 2)[:, None]), no=(float(jb[0]), 2, float(jb[1])),
                        he=(N * r2, 1, float(CHI2.sf(N * r2, 1)), r2 / (1 - r2) * (N - 2), float(stats.f.sf(r2 / (1 - r2) * (N - 2), 1, N - 2))), ar=(ar, h, float(CHI2.sf(ar, h))), dw=float((np.diff(e) ** 2).sum() / (e @ e))))
    return out


# ================================================================ choice of zeros in the short run
def zeros(c, r, how="sbc", t=1.0, keep=()):
    """Exclusion restrictions of the short run, equation by equation: the regressor with the smallest t statistic leaves while the criterion improves."""
    b = c.Vec[:, :r] if r else np.zeros((c.L.shape[1], 0))
    F = np.column_stack([c.U, c.L @ b])
    M = np.ones((c.n, c.W.shape[1]), bool)
    pen = {"aic": 1., "sbc": math.log(c.nn) / 2, "hq": math.log(math.log(c.nn))}.get(how, 1.)
    R0, W = J.purge(c.dY, F), J.purge(c.W, F)
    for i in range(c.n):
        on = list(range(W.shape[1]))
        y = R0[:, i]
        ic = lambda q: -c.nn / 2 * math.log(((J.purge(y[:, None], W[:, q]) if q else y[:, None]) ** 2).sum()) - pen * len(q)
        cur = ic(on)
        while [j for j in on if j not in keep]:
            P = syminv(W[:, on].T @ W[:, on])
            g = P @ W[:, on].T @ y
            e = y - W[:, on] @ g
            tt = np.abs(g) / np.sqrt(np.diag(P) * (e @ e) / max(c.nn - len(on) - F.shape[1], 1))
            for k_, j in enumerate(on):
                if j in keep:
                    tt[k_] = np.inf
            d = int(tt.argmin())
            q = on[:d] + on[d + 1:]
            v = ic(q)
            if (tt[d] < t) if how == "t" else (v > cur):
                on, cur = q, v
            else:
                break
        M[i] = False
        M[i, on] = True
    return M


# ================================================================ complete system
class Full(V.Vecm):
    """The conditional system and the equations of the exogenous series joined into one system in levels."""

    def __init__(s, c, m, sx, D=None, own="all"):
        s.c, s.m, s.sx, s.own, s.D = c, m, sx, own, D
        s.Z = np.column_stack([c.Y, c.X])
        s.k, s.T, s.r, s.b, s.nz = c.m, c.T, m["r"], m["b"], 0
        s.p = max(c.p, c.q, sx if own != "none" else 1, 1)
        s.m0 = max(c.m0, sx)
        s.pf = s.m0                                          # periods lost at the start
        s.A, s.E, s.Bx = s._make(c, m, s.Z)
        s.n = len(s.E)
        s.Sml = s.E.T @ s.E / s.n
        s.df = min(m["df"], s.n - (s.Bx.shape[0] if s.Bx is not None else 0))
        s.S = s.E.T @ s.E / s.df
        s.F = s._det(s.Z, s.A, s.E)
        s.v = dict(a=np.vstack([m["a"], np.zeros((c.k, s.r))]), b=m["b"], G=None, e=s.E, dof=s.df, Om=s.Sml, r=s.r)

    def _make(s, c, m, Z):
        n, k, K = c.n, c.k, c.m
        Pi = np.zeros((K, K))
        if m["r"]:
            Pi[:n] = m["a"] @ m["b"][:K].T
        G = np.zeros((max(s.p, 1), K, K))                    # G[j]: coefficient of the changes j periods before; G[0] holds the current changes of X
        for j, (a, i, l) in enumerate(c.wk):
            if a == "y":
                G[l, :n, i] = m["psi"][:, j]
            elif a == "x":
                G[l, :n, n + i] = m["psi"][:, j]
        Lm = G[0, :n, n:].copy()
        G[0] = 0
        e = m["E"][s.m0 - c.m0:]
        Bx = None
        if k:
            dX, H, g, _ = marginal(c, s.sx, s.D, s.own)
            Bx = np.linalg.lstsq(H, dX, rcond=None)[0] if H.shape[1] else np.zeros((0, k))
            ex = dX - H @ Bx
            for j, (a, i, l) in enumerate(g):
                if a == "z":
                    G[l, n:, i] = Bx[j]
            for l in range(1, len(G)):
                G[l, :n] += Lm @ G[l, n:]
            e = np.column_stack([e + ex @ Lm.T, ex])
        A = np.zeros((s.p, K, K))
        A[0] = np.eye(K) + Pi
        for l in range(1, s.p):
            A[l - 1] += G[l]
            A[l] -= G[l]
        s.Lm = Lm
        return A, e, Bx

    def _det(s, Z, A, E):
        F = Z[s.m0:] - E
        for j in range(len(A)):
            F = F - Z[s.m0 - 1 - j:len(Z) - 1 - j] @ A[j].T
        return F

    @property
    def Y0(s):
        return s.Z[s.m0 - s.p:s.m0]

    def simulate(s, E):
        Y = V._sim(ca(s.Y0), ca(s.F), ca(s.A), ca(E))
        return np.vstack([s.Z[:s.m0 - s.p], Y])

    def refit(s, Z):
        c = remake(s.c, Z)
        m = c.model(s.b)
        t = copy.copy(s)
        A, E, _ = t._make(c, m, Z)
        return A, E.T @ E / s.df, E, np.vstack([m["a"], np.zeros((c.k, s.r))]).T

    def longrun(s):
        a, b = s.v["a"], s.b[:s.k]
        r, k = s.r, s.k
        ao = np.linalg.svd(a.T)[2][r:].T if r else np.eye(k)
        bo = np.linalg.svd(b.T)[2][r:].T if r else np.eye(k)
        G = np.eye(k) + sum((j * s.A[j] for j in range(len(s.A))), np.zeros((k, k)))
        return bo @ np.linalg.solve(ao.T @ G @ bo, ao.T), ao, bo

    def future(s, H, D=None):
        """Fixed part of the levels in the next H periods. D: values of the other fixed regressors."""
        c, m, n, k = s.c, s.m, s.c.n, s.c.k
        t = np.arange(c.T + 1, c.T + H + 1.)
        U = np.column_stack([np.ones(H)] * (c.case >= 3) + [t] * (c.case == 5)) if c.case >= 3 else np.zeros((H, 0))
        F = np.zeros((H, n + k))
        F[:, :n] = U @ m["c"].T
        if c.case in (2, 4) and s.r:
            F[:, :n] += (np.ones(H) if c.case == 2 else t)[:, None] * (m["a"] @ m["b"][-1])
        for j, (a, i, l) in enumerate(c.wk):
            if a == "d":
                F[:, :n] += np.outer(D[:, i], m["psi"][:, j])
        if k:
            _, _, g, _ = marginal(c, s.sx, s.D, s.own)
            x = np.zeros((H, k))
            for j, (a, i, l) in enumerate(g):
                if a in ("c", "t", "d"):
                    x += np.outer(np.ones(H) if a == "c" else t if a == "t" else D[:, i], s.Bx[j])
            F[:, n:] = x
            F[:, :n] += x @ s.Lm.T
        return F


class Hold(V.Vecm):
    """The conditional system with the exogenous series kept as observed: used for samples given X and for the tests of the residuals."""

    def __init__(s, c, m):
        s.c, s.k, s.T, s.r, s.b, s.nz, s.p = c, c.n, c.T, m["r"], m["b"], 0, max(c.p, 1)
        s.m = m
        s.E, s.S, s.Sml, s.df, s.n = m["E"], m["S"], m["Sml"], m["df"], c.nn
        s.Z = c.Y
        s.X = m["f"]["H"]
        A = np.zeros((s.p, c.n, c.n))
        A[0] = np.eye(c.n) + (m["a"] @ m["b"][:c.n].T if s.r else 0)
        for j, (a, i, l) in enumerate(c.wk):
            if a == "y":
                A[l - 1][:, i] += m["psi"][:, j]
                A[l][:, i] -= m["psi"][:, j]
        s.A = A
        F = c.Y[c.m0:] - s.E
        for j in range(s.p):
            F = F - c.Y[c.m0 - 1 - j:c.T - 1 - j] @ A[j].T
        s.F = F
        s.v = dict(a=m["a"], b=m["b"])

    def simulate(s, E):
        c = s.c
        return np.vstack([c.Y[:c.m0 - s.p], V._sim(ca(c.Y[c.m0 - s.p:c.m0]), ca(s.F), ca(s.A), ca(E))])

    def redo(s, Y):
        """Residuals and regressors of a sample, for the bootstrap of the tests of the residuals."""
        c = remake(s.c, np.column_stack([Y, s.c.X]))
        m = c.model(s.b)
        return m["E"], m["f"]["H"]


def remake(c, Z):
    """The same model on another sample, without the rank tests."""
    t = copy.copy(c)
    t.Y, t.X = Z[:, :c.n], Z[:, c.n:]
    m0 = c.m0
    t.dY = _lagd(t.Y, 0)[m0:]
    L = c.L.copy()
    L[:, :c.m] = Z[m0 - 1:-1]
    t.L = L
    W = [np.zeros((c.nn, 0))]
    nd = sum(a == "d" for a, _, _ in c.wk)
    W.append(c.W[:, :nd])
    for j in range(max(c.p, c.q)):
        if j and j < c.p:
            W.append(_lagd(t.Y, j)[m0:])
        if j < c.q and c.k:
            W.append(_lagd(t.X, j)[m0:])
    t.W = np.column_stack(W)
    return t


def again(c, Z):
    """The same model on another sample, with its moments."""
    t = remake(c, Z)
    if t.full:
        t.R0, t.R1 = (J.purge(a, np.column_stack([t.U, t.W])) for a in (t.dY, t.L))
    else:
        t._short()
    t._rank()
    return t


# ================================================================ bootstrap
def sampler(E, kind, rng, scale=1.):
    """Function that returns errors for one sample."""
    n, k = E.shape
    U = (E - E.mean(0)) * scale
    if kind in ("par", "m2"):
        C = np.linalg.cholesky(np.atleast_2d(U.T @ U / n))
        z = np.linalg.solve(C, U.T).T.ravel()
    g = (1 + math.sqrt(5)) / 2

    def f():
        if kind == "iid":
            return U[rng.integers(0, n, n)]
        if kind == "par":
            return rng.standard_normal((n, k)) @ C.T
        if kind == "m2":
            return z[rng.integers(0, len(z), (n, k))] @ C.T
        w = rng.choice([-1., 1.], n) if kind == "rade" else rng.standard_normal(n) if kind == "norm" else np.where(rng.random(n) < g / math.sqrt(5), 1 - g, g)
        return U * w[:, None]
    return f


def _source(c, r, sx, D, own, hold, b=None):
    m = c.model(c.Vec[:, :r] if b is None else b)
    if hold or not c.k:
        h = Hold(c, m)
        return h, lambda e: np.column_stack([h.simulate(e), c.X])
    f = Full(c, m, sx, D, own)
    return f, f.simulate


def bootrank(c, sx, D=None, own="all", kind="iid", B=399, seed=1, hold=False, ranks=None, cb=None, every=False):
    """Bootstrap of the rank tests: the system with rank r makes the samples (Cavaliere, Rahbek and Taylor 2012, 2014), with the exogenous series made by their own equations or kept."""
    out = []
    ranks = range(c.n) if ranks is None else ranks
    big = 1e6 * (1 + np.abs(np.column_stack([c.Y, c.X])).max())
    for r in ranks:
        f, sim = _source(c, r, sx, D, own, hold)
        a = np.abs(f.roots()).max()
        g = sampler(f.E, kind, np.random.default_rng(seed + 1009 * r))
        S, X = [], []
        for b in range(B):
            Z = sim(ca(g()))
            if not np.isfinite(Z).all() or np.abs(Z).max() > big:
                continue
            try:
                t = again(c, Z)
            except (ModelError, np.linalg.LinAlgError):
                continue
            S.append(t.trace)
            X.append(t.max)
            if cb and b % 25 == 0:
                cb((len(out) + b / B) / len(ranks))
        S, X = np.array(S).reshape(-1, c.n), np.array(X).reshape(-1, c.n)
        out.append(dict(r=r, root=a, draws=S[:, r], drawsm=X[:, r], ptrace=(1 + (S[:, r] >= c.trace[r]).sum()) / (1 + len(S)), pmax=(1 + (X[:, r] >= c.max[r]).sum()) / (1 + len(X)),
                        cvtrace=np.quantile(S[:, r], [.9, .95, .99]) if len(S) else np.full(3, np.nan), cvmax=np.quantile(X[:, r], [.9, .95, .99]) if len(X) else np.full(3, np.nan), n=len(S), **(dict(S=S, X=X) if every else {})))
    return out


def bootlr(c, r, sm, R, v, sx, D=None, own="all", kind="iid", B=199, seed=1, hold=False, cb=None):
    """Bootstrap of the test of the over-identifying restrictions: samples made by the restricted system (Garratt, Lee, Pesaran and Shin 2003)."""
    f, sim = _source(c, r, sx, D, own, hold, sm["b"])
    g = sampler(f.E, kind, np.random.default_rng(seed))
    big = 1e6 * (1 + np.abs(np.column_stack([c.Y, c.X])).max())
    out, bs = [], []
    for b in range(B):
        Z = sim(ca(g()))
        if not np.isfinite(Z).all() or np.abs(Z).max() > big:
            continue
        try:
            t = again(c, Z)
            if t.full:
                q = lrsm(t, r, R, v, sm["b"], starts=0)
                l0 = t.ll[r]
            else:
                l0 = estimate(t, r, norm=sm["norm"], most=8)[1]["ll"]
                q = estimate(t, r, R, v, b0=sm["b"], most=8)[1]
        except (ModelError, np.linalg.LinAlgError):
            continue
        out.append(2 * (l0 - q["ll"]))
        bs.append(q["b"])
        if cb and b % 10 == 0:
            cb(b / B)
    return np.array(out), np.array(bs)


# ================================================================ dynamics
def profiles(M, H, D=()):
    """Persistence profiles of the relations, and those of the bootstrap systems D (list of A, S, ..)."""
    b = M.b[:M.k]

    def one(A, S):
        R = np.einsum("ir,hij->hrj", b, V.ma(ca(A), H))
        v = np.einsum("hrj,jk,hrk->hr", R, S, R)
        return v / v[0]
    return one(M.A, M.S), np.array([one(d[0], d[1]) for d in D])


def relirf(M, P, H, D=(), scale=None):
    """Responses of the relations to the shocks (columns of P)."""
    b = M.b[:M.k]
    one = lambda A, Q: np.einsum("ir,hij,jl->hrl", b, V.ma(ca(A), H), Q)
    return one(M.A, P), np.array([one(d[0], d[2]) for d in D if d[2] is not None])


def recursive(Y, X, p, q, case, r, D=None, start=.5, window=None, norm=None, step=1):
    """Trace statistics, relations and speeds of adjustment on growing samples or moving windows."""
    T = len(Y)
    lo = max(int(start * T), (p * Y.shape[1] + (q + 1) * X.shape[1]) + 16) if window is None else window
    if lo > T - 4:
        raise ModelError("The first sample is too long for this number of periods.")
    E, tr, be, al = np.arange(lo, T + 1, step), [], [], []
    for e in E:
        s = 0 if window is None else e - window
        try:
            c = Cond(Y[s:e], X[s:e], p, q, case, None if D is None else D[s:e])
            tr.append(c.trace)
            b = c.johansen(r, norm)
            be.append(b)
            al.append(c.model(b)["a"])
        except (ModelError, np.linalg.LinAlgError):
            tr.append(np.full(Y.shape[1], np.nan))
            be.append(np.full((Y.shape[1] + X.shape[1] + (case in (2, 4)), r), np.nan))
            al.append(np.full((Y.shape[1], r), np.nan))
    return E, np.array(tr), np.array(be), np.array(al)
