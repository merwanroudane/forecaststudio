"""Bayesian structural time series and the causal impact of an event (Brodersen, Gallusser, Koehler, Remy and Scott 2015).
Gibbs sampler: simulation smoother of Durbin and Koopman (2002) for the states, truncated inverse gamma draws for the variances, stochastic search over the regressors."""
import numpy as np
from numba import njit
from .base import ModelError

TREND = {"level": "Local level", "trend": "Local linear trend", "semi": "Level with a slope that returns to its mean", "fixed": "Constant level"}


@njit(cache=True)
def _sig2(df, ss, up):
    """Draw of a variance: 1/s2 ~ Gamma(df/2, 2/ss), with s2 below up."""
    a, b = df / 2, 2 / ss
    lo = 1 / up if up > 0 else 0.
    for _ in range(400):
        g = np.random.gamma(a, b)
        if g > lo:
            return 1 / g
    return up


@njit(cache=True)
def _filter(y, ok, Z, TA, TH, adv, RQ, P1, s2, v, F, K):
    m, d = len(y), len(P1)
    a = np.zeros(d)
    P = P1.copy()
    for t in range(m):
        T = TA if adv[t] else TH
        z = Z[t]
        if ok[t]:
            PZ = P @ z
            f = max(z @ PZ + s2, 1e-12)
            v[t] = y[t] - z @ a
            F[t] = f
            k = (T @ PZ) / f
            K[t] = k
            a = T @ a + k * v[t]
            P = T @ P @ T.T - np.outer(k, k) * f
        else:
            v[t], F[t] = 0., -1.
            K[t] = 0.
            a = T @ a
            P = T @ P @ T.T
        for i in range(d):
            P[i, i] += RQ[i]
            for j in range(i):
                P[i, j] = P[j, i] = .5 * (P[i, j] + P[j, i])


@njit(cache=True)
def _simsmooth(y, ok, Z, TA, TH, adv, RQ, a1, L1, P1, s2, ic, v, F, K):
    """One draw of the states. ic: intercept of the transition."""
    m, d = len(y), len(P1)
    A = np.empty((m, d))
    ys = np.zeros(m)
    x = a1 + L1 @ np.random.standard_normal(d)
    sq = np.sqrt(RQ)
    so = np.sqrt(s2)
    for t in range(m):
        A[t] = x
        if ok[t]:
            ys[t] = y[t] - Z[t] @ x - so * np.random.standard_normal()
        x = (TA if adv[t] else TH) @ x + ic
        for i in range(d):
            if sq[i] > 0:
                x[i] += sq[i] * np.random.standard_normal()
    _filter(ys, ok, Z, TA, TH, adv, RQ, P1, s2, v, F, K)
    r = np.zeros(d)
    S = np.empty((m, d))
    for t in range(m - 1, -1, -1):
        T = TA if adv[t] else TH
        if ok[t]:
            u = v[t] / F[t] - K[t] @ r
            r = Z[t] * u + T.T @ r
        else:
            r = T.T @ r
        S[t] = r
    h = P1 @ S[0]
    A[0] += h
    for t in range(m - 1):
        h = (TA if adv[t] else TH) @ h + RQ * S[t + 1]
        A[t + 1] += h
    return A


@njit(cache=True)
def _marg(g, XX, Xy, yy, Om, bp, N, se, lp, lq):
    """Log marginal likelihood of a set of regressors and the pieces of its posterior."""
    ix = np.flatnonzero(g)
    k = len(ix)
    l = 0.
    for j in range(len(g)):
        l += lp[j] if g[j] else lq[j]
    b = np.zeros(k)
    if k == 0:
        s = se + yy
        return l - N / 2 * np.log(s), s, b, np.zeros((0, 0))
    O, V, r = np.empty((k, k)), np.empty((k, k)), np.empty(k)
    p0 = np.empty(k)
    for i in range(k):
        r[i], p0[i] = Xy[ix[i]], bp[ix[i]]
        for j in range(k):
            O[i, j] = Om[ix[i], ix[j]]
            V[i, j] = XX[ix[i], ix[j]] + O[i, j]
    ob = O @ p0
    L = np.linalg.cholesky(V)
    Lo = np.linalg.cholesky(O)
    b = np.linalg.solve(V, r + ob)
    s = se + yy + p0 @ ob - b @ (r + ob)
    if s <= 0:
        s = 1e-300
    d = 0.
    for i in range(k):
        d += np.log(Lo[i, i]) - np.log(L[i, i])
    return l + d - N / 2 * np.log(s), s, b, L


@njit(cache=True)
def _gibbs(y, ok, X, kind, S, dur, dyn, niter, burn, chain, plev, msize, r2, pdf, ginfo, dshr, flips, seed, sdy, y1, upobs, sdx):
    np.random.seed(seed)
    m, J = len(y), X.shape[1]
    ntr = 1 if kind in (0, 3) else 2
    ns = S - 1 if S > 1 else 0
    nd = J if dyn else 0
    d = ntr + ns + nd
    TA, TH = np.zeros((d, d)), np.zeros((d, d))
    for M_ in (TA, TH):
        M_[0, 0] = 1
        if ntr == 2:
            M_[0, 1] = M_[1, 1] = 1
        for j in range(nd):
            M_[ntr + ns + j, ntr + ns + j] = 1
    if ns:
        TA[ntr, ntr:ntr + ns] = -1
        for i in range(1, ns):
            TA[ntr + i, ntr + i - 1] = 1
        for i in range(ns):
            TH[ntr + i, ntr + i] = 1
    adv = np.ones(m, np.bool_)
    for t in range(m):
        adv[t] = (t + 1) % dur == 0
    Z = np.zeros((m, d))
    Z[:, 0] = 1
    if ns:
        Z[:, ntr] = 1
    for j in range(nd):
        Z[:, ntr + ns + j] = X[:, j]
    a1 = np.zeros(d)
    a1[0] = y1
    p1 = np.full(d, sdy * sdy)
    for j in range(nd):
        p1[ntr + ns + j] = (sdy / sdx[j]) ** 2
    P1, L1 = np.diag(p1), np.diag(np.sqrt(p1))
    n = ok.sum()
    stat = J > 0 and not dyn
    XX, Om = np.zeros((J, J)), np.zeros((J, J))
    pi = min(1., msize / max(J, 1))
    lp, lq = np.full(J, np.log(pi)), np.full(J, np.log(max(1 - pi, 1e-300)))
    g = np.ones(J, np.bool_)
    beta, bp = np.zeros(J), np.zeros(J)
    if stat:
        for i in range(J):
            for j in range(J):
                s = 0.
                for t in range(m):
                    if ok[t]:
                        s += X[t, i] * X[t, j]
                XX[i, j] = s
        Om = ginfo / n * ((1 - dshr) * XX + dshr * np.diag(np.diag(XX)))
        for i in range(J):
            Om[i, i] = max(Om[i, i], 1e-8)
    se = pdf * (1 - r2) * sdy * sdy
    s2 = (.1 * sdy) ** 2
    sl, st, sq = (plev * sdy) ** 2, (plev * sdy) ** 2, (.01 * sdy) ** 2
    if kind == 3:
        sl = 0.
    D, ph = 0., .5
    sb = np.zeros(nd)
    for j in range(nd):
        sb[j] = (.01 * sdy / sdx[j]) ** 2
    nk = niter - burn
    MU, SE, RG, BE, GA, SG = np.empty((nk, m)), np.empty((nk, m)), np.empty((nk, m)), np.zeros((nk, J)), np.zeros((nk, J)), np.zeros((nk, 6))
    v, F, K = np.zeros(m), np.zeros(m), np.zeros((m, d))
    pe, pn = np.zeros(m), 0
    dyb = np.zeros((nk if dyn else 0, m, J))
    RQ, ic = np.zeros(d), np.zeros(d)
    a0 = np.zeros(d)
    for it in range(niter):
        RQ[0] = sl
        if ntr == 2:
            RQ[1] = st
        if kind == 2:
            TA[1, 1] = TH[1, 1] = ph
            ic[1] = D * (1 - ph)
        if ns:
            RQ[ntr] = sq
        for j in range(nd):
            RQ[ntr + ns + j] = sb[j]
        yk = y - X @ beta if stat else y.copy()
        # the seasonal pattern moves only when a season ends: variance only at those dates
        if dur > 1 and ns:
            A = _simdur(yk, ok, Z, TA, TH, adv, RQ, a1, L1, P1, s2, ic, v, F, K, ntr)
        else:
            A = _simsmooth(yk, ok, Z, TA, TH, adv, RQ, a1, L1, P1, s2, ic, v, F, K)
        # variances of the states
        s = 0.
        for t in range(m - 1):
            e = A[t + 1, 0] - A[t, 0] - (A[t, 1] if ntr == 2 else 0.)
            s += e * e
        if kind != 3:
            sl = _sig2(32 + m - 1, 32 * (plev * sdy) ** 2 + s, sdy * sdy)
        if ntr == 2:
            if kind == 2:                                       # mean and persistence of the slope
                sx = sxx = sxy = 0.
                w = (1 - ph) ** 2 * (m - 1) / st + 1 / (sdy * sdy)
                for t in range(m - 1):
                    sx += (A[t + 1, 1] - ph * A[t, 1]) * (1 - ph)
                D = sx / st / w + np.random.standard_normal() / np.sqrt(w)
                for t in range(m - 1):
                    sxx += (A[t, 1] - D) ** 2
                    sxy += (A[t, 1] - D) * (A[t + 1, 1] - D)
                w = sxx / st + 1
                for _ in range(100):
                    q = sxy / st / w + np.random.standard_normal() / np.sqrt(w)
                    if abs(q) < 1:
                        ph = q
                        break
            s = 0.
            for t in range(m - 1):
                e = A[t + 1, 1] - (A[t, 1] if kind == 1 else D + ph * (A[t, 1] - D))
                s += e * e
            st = _sig2(32 + m - 1, 32 * (plev * sdy) ** 2 + s, sdy * sdy)
        if ns:
            s, c = 0., 0
            for t in range(m - 1):
                if adv[t]:
                    e = A[t + 1, ntr]
                    for i in range(ns):
                        e += A[t, ntr + i]
                    s += e * e
                    c += 1
            sq = _sig2(.01 + c, .01 * (.01 * sdy) ** 2 + s, sdy * sdy)
        for j in range(nd):
            s = 0.
            q = ntr + ns + j
            for t in range(m - 1):
                s += (A[t + 1, q] - A[t, q]) ** 2
            sb[j] = _sig2(1. + m - 1, (.01 * sdy / sdx[j]) ** 2 + s, 0.)
        mu = A[:, 0].copy()
        se_ = A[:, ntr].copy() if ns else np.zeros(m)
        rg = np.zeros(m)
        if dyn:
            for t in range(m):
                for j in range(J):
                    rg[t] += X[t, j] * A[t, ntr + ns + j]
        if stat:
            N = pdf + n
            Xy, yy = np.zeros(J), 0.
            for t in range(m):
                if ok[t]:
                    e = y[t] - mu[t] - se_[t]
                    yy += e * e
                    for j in range(J):
                        Xy[j] += X[t, j] * e
            od = np.random.permutation(J)
            for i in range(J if flips <= 0 else min(flips, J)):
                j = od[i]
                if pi >= 1:
                    continue
                g[j] = False
                l0 = _marg(g, XX, Xy, yy, Om, bp, N, se, lp, lq)[0]
                g[j] = True
                l1 = _marg(g, XX, Xy, yy, Om, bp, N, se, lp, lq)[0]
                g[j] = np.random.random() < 1 / (1 + np.exp(min(max(l0 - l1, -700.), 700.)))
            _, s, b, L = _marg(g, XX, Xy, yy, Om, bp, N, se, lp, lq)
            s2 = _sig2(N, s, upobs if upobs > 0 else 1e300)
            beta[:] = 0
            ix = np.flatnonzero(g)
            if len(ix):
                b = b + np.sqrt(s2) * np.linalg.solve(L.T, np.random.standard_normal(len(ix)))
                for i in range(len(ix)):
                    beta[ix[i]] = b[i]
            rg = X @ beta
        else:
            s = 0.
            for t in range(m):
                if ok[t]:
                    s += (y[t] - mu[t] - se_[t] - rg[t]) ** 2
            s2 = _sig2(32 + n, 32 * (plev * sdy) ** 2 + s, (.1 * sdy) ** 2) if dyn else _sig2(.01 + n, .01 * sdy * sdy + s, (1.2 * sdy) ** 2)
        if it >= burn:
            k = it - burn
            MU[k], SE[k], RG[k] = mu, se_, rg
            if stat:
                BE[k] = beta
                for j in range(J):
                    GA[k, j] = g[j]
            if dyn:
                for j in range(J):
                    GA[k, j] = 1
                    BE[k, j] = A[:, ntr + ns + j].mean()
                    dyb[k, :, j] = A[:, ntr + ns + j]
            SG[k, 0], SG[k, 1], SG[k, 2], SG[k, 3] = np.sqrt(s2), np.sqrt(sl), np.sqrt(st) if ntr == 2 else 0., np.sqrt(sq) if ns else 0.
            SG[k, 4], SG[k, 5] = D, ph
            if k % 10 == 0:                                     # one-step errors of the filter
                yk = y - rg - Z @ a1 if stat else y - Z @ a1
                _filter(yk, ok, Z, TA, TH, adv, RQ, P1, s2, v, F, K)
                for t in range(m):
                    pe[t] += v[t] if ok[t] else 0.
                pn += 1
    return MU, SE, RG, BE, GA, SG, pe / max(pn, 1), dyb


@njit(cache=True)
def _simdur(y, ok, Z, TA, TH, adv, RQ, a1, L1, P1, s2, ic, v, F, K, q):
    """The same draw when a season lasts several periods: its shock comes only when the season changes."""
    m, d = len(y), len(P1)
    A, ys = np.empty((m, d)), np.zeros(m)
    x = a1 + L1 @ np.random.standard_normal(d)
    so = np.sqrt(s2)
    R0 = RQ.copy()
    R0[q] = 0
    for t in range(m):
        A[t] = x
        if ok[t]:
            ys[t] = y[t] - Z[t] @ x - so * np.random.standard_normal()
        x = (TA if adv[t] else TH) @ x + ic
        r = RQ if adv[t] else R0
        for i in range(d):
            if r[i] > 0:
                x[i] += np.sqrt(r[i]) * np.random.standard_normal()
    a, P = np.zeros(d), P1.copy()
    for t in range(m):
        T = TA if adv[t] else TH
        z = Z[t]
        if ok[t]:
            PZ = P @ z
            f = max(z @ PZ + s2, 1e-12)
            v[t], F[t] = ys[t] - z @ a, f
            K[t] = (T @ PZ) / f
            a = T @ a + K[t] * v[t]
            P = T @ P @ T.T - np.outer(K[t], K[t]) * f
        else:
            K[t] = 0.
            a, P = T @ a, T @ P @ T.T
        r = RQ if adv[t] else R0
        for i in range(d):
            P[i, i] += r[i]
        P = (P + P.T) / 2
    r_ = np.zeros(d)
    S = np.empty((m, d))
    for t in range(m - 1, -1, -1):
        T = TA if adv[t] else TH
        r_ = Z[t] * (v[t] / F[t] - K[t] @ r_) + T.T @ r_ if ok[t] else T.T @ r_
        S[t] = r_
    h = P1 @ S[0]
    A[0] += h
    for t in range(m - 1):
        h = (TA if adv[t] else TH) @ h + (RQ if adv[t] else R0) * S[t + 1]
        A[t + 1] += h
    return A


class Bsts:
    """y: outcome with its real values; fit: which periods estimate the model (those before the policy)."""

    def __init__(s, y, X, xn, fit, trend="level", season=1, dur=1, dyn=False, draws=1000, burn=None, chains=1, plev=.01, msize=3., r2=.8, pdf=50., ginfo=.01, dshr=.5, flips=-1, seed=1, cb=None):
        y = np.asarray(y, float)
        n = len(y)
        X = np.zeros((n, 0)) if X is None else np.asarray(X, float).reshape(n, -1)
        fit = np.asarray(fit, bool) & np.isfinite(y)
        if fit.sum() < 8:
            raise ModelError("Too few periods before the policy for this model.")
        s.my, s.sy = y[fit].mean(), y[fit].std(ddof=1)
        if not s.sy > 0:
            raise ModelError("The series does not vary before the policy.")
        s.mx, s.sx = X[fit].mean(0), X[fit].std(0, ddof=1)
        if X.shape[1] and (s.sx < 1e-12 * (1 + np.abs(s.mx))).any():
            raise ModelError("A control series does not vary before the policy. Leave it out.")
        Y, W = np.where(fit, (y - s.my) / s.sy, 0.), (X - s.mx) / np.where(s.sx > 0, s.sx, 1)
        burn = max(100, draws // 10) if burn is None else burn
        k = {"level": 0, "trend": 1, "semi": 2, "fixed": 3}[trend]
        out = []
        for c in range(chains):
            out.append(_gibbs(Y, fit, np.ascontiguousarray(W), k, int(season), int(dur), bool(dyn and X.shape[1]), burn + draws, burn, c, float(plev), float(msize), float(r2), float(pdf), float(ginfo), float(dshr), int(flips), seed + 1000 * c, 1., float(Y[fit][0]), 1.44,
                              np.ones(X.shape[1])))
            if cb:
                cb((c + 1) / chains)
        J = lambda i: np.concatenate([o[i] for o in out])
        s.level, s.season, s.reg = J(0) * s.sy + s.my, J(1) * s.sy, J(2) * s.sy
        s.G, s.sig, s.dyb = J(4), J(5), J(7)
        s.sig[:, :4] *= s.sy
        s.sig[:, 4] *= s.sy
        s.B = J(3) * s.sy / s.sx if X.shape[1] else J(3)
        s.state = s.level + s.season + s.reg
        r = np.random.default_rng(seed)
        s.draws = s.state + s.sig[:, :1] * r.standard_normal(s.state.shape)
        s.pe = np.mean([o[6] for o in out], 0) * s.sy
        s.y, s.X, s.xn, s.fit, s.chains, s.nd, s.trend, s.S, s.dyn = y, X, list(xn), fit, chains, draws, trend, season, dyn
        s.has = k, int(season) > 1, X.shape[1] > 0

    def diag(s):
        """Convergence of the variances and of the effect: name, mean, effective draws, Geweke z, R-hat."""
        L = [("Standard deviation of the noise", s.sig[:, 0])]
        if s.trend != "fixed":
            L.append(("Standard deviation of the level", s.sig[:, 1]))
        if s.trend in ("trend", "semi"):
            L.append(("Standard deviation of the slope", s.sig[:, 2]))
        if s.trend == "semi":
            L += [("Mean of the slope", s.sig[:, 4]), ("Persistence of the slope", s.sig[:, 5])]
        if s.S > 1:
            L.append(("Standard deviation of the seasons", s.sig[:, 3]))
        a = ~s.fit
        if a.any():
            L.append(("Mean of the path without the policy", s.state[:, a].mean(1)))
        return [(n, d, *chainstats(d, s.chains)) for n, d in L]


def chainstats(d, c):
    """Mean, effective number of draws, Geweke z, potential scale reduction (split chains)."""
    n = len(d) // c
    D = d.reshape(c, n)
    e = 0.
    for x in D:
        z = x - x.mean()
        v = z @ z / n
        if v <= 0:
            return d.mean(), float(len(d)), 0., 1.
        f = np.fft.rfft(z, 2 * n)
        r = np.fft.irfft(f * np.conj(f))[:n] / n / v
        s, t = 1., 1
        while t + 1 < n and r[t] + r[t + 1] > 0:                # positive pairs, Geyer (1992)
            s += 2 * (r[t] + r[t + 1])
            t += 2
        e += n / s
    a, b = D[0][:max(n // 10, 2)], D[0][n // 2:]
    from .pol import lrv
    g = (a.mean() - b.mean()) / np.sqrt(lrv(a - a.mean()) / len(a) + lrv(b - b.mean()) / len(b))
    H = D[:, :n // 2 * 2].reshape(2 * c, -1)
    w, m = H.var(1, ddof=1).mean(), H.shape[1]
    rh = np.sqrt(((m - 1) / m * w + H.mean(1).var(ddof=1)) / w)
    return d.mean(), min(e, float(len(d))), g, rh
