"""Hierarchies of series and of frequencies: structure, reconciliation, coherent distributions.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
from .base import ModelError

RC = {"base": "None: each series alone", "bu": "Bottom-up", "tdp": "Top-down, mean proportions", "tdh": "Top-down, proportions of the means", "tdf": "Top-down, forecast proportions", "mo": "Middle-out", "ols": "OLS", "wlss": "WLS, by number of series", "wlsv": "WLS, by error variance", "mint": "MinT, full covariance shrunk", "mints": "MinT, sample covariance", "erm": "Learned on past errors (ERM)", "avg": "Mean of OLS, WLS and MinT"}


def structure(Y, names, tol=1e-3):
    """Finds which series are sums of others. Y: periods x series. Returns the summing matrix, the order and the bottom series."""
    n, m = Y.shape
    sc = np.abs(Y).mean(0)
    o = np.argsort(-sc)
    ch = {}
    import itertools
    for i in o:
        small = [j for j in o if sc[j] < sc[i] * (1 - 1e-6)]
        best = None
        A = Y[:, small]
        if len(small) >= 2:
            from scipy.optimize import nnls
            k = min(n, 80)
            for r in (2, 3, 4):                                                # the shortest sum of direct children
                if len(small) <= (14 if r < 4 else 10):
                    for c in itertools.combinations(range(len(small)), r):
                        if np.abs(A[:, list(c)].sum(1) - Y[:, i]).mean() < tol * sc[i]:
                            best = [small[q] for q in c]
                            break
                if best:
                    break
            if best is None:
                w, _ = nnls(A[-k:], Y[-k:, i])
                c = np.flatnonzero(w > .5)
                if len(c) >= 2 and np.abs(A[:, c].sum(1) - Y[:, i]).mean() < tol * sc[i]:
                    best = [small[q] for q in c]
        if best:
            ch[i] = best
    return ch


def summing(ch, m):
    bottom = [i for i in range(m) if i not in ch]

    def leaves(i):
        return [i] if i not in ch else [q for j in ch[i] for q in leaves(j)]
    S = np.zeros((m, len(bottom)))
    for i in range(m):
        for q in leaves(i):
            S[i, bottom.index(q)] += 1
    if (S > 1).any():
        raise ModelError("A series is counted twice in a total. Check the structure.")
    return S, bottom


def shrink(E):
    """Schäfer and Strimmer: correlations towards zero."""
    n, m = E.shape
    X = E - 0
    s = np.sqrt((X ** 2).mean(0))
    s = np.where(s > 0, s, 1e-9)
    Z = X / s
    R = Z.T @ Z / n
    V = ((Z ** 2).T @ (Z ** 2) / n - R ** 2) * n / max(n - 1, 1) / n
    o = ~np.eye(m, dtype=bool)
    l = float(np.clip(V[o].sum() / max((R[o] ** 2).sum(), 1e-12), 0, 1))
    R = (1 - l) * R + l * np.eye(m)
    return R * np.outer(s, s), l


def gmat(how, S, E, Y=None, F=None, A=None, mid=None):
    """Matrix G: bottom = G @ base. E: one-step errors (periods x series)."""
    m, b = S.shape
    if how == "bu":
        G = np.zeros((b, m))
        for j in range(b):
            i = np.flatnonzero((S[:, j] == 1) & (S.sum(1) == 1))[0]
            G[j, i] = 1
        return G
    if how in ("ols", "wlss", "wlsv", "mint", "mints"):
        if how == "ols":
            W = np.eye(m)
        elif how == "wlss":
            W = np.diag(S.sum(1))
        elif how == "wlsv":
            W = np.diag(np.maximum((E ** 2).mean(0), 1e-12 * (E ** 2).mean() + 1e-300))
        elif how == "mint":
            W = shrink(E)[0]
        else:
            if len(E) < m + 5:
                raise ModelError("The sample covariance needs more periods than series.")
            W = E.T @ E / len(E)
        Wi = np.linalg.pinv(W, hermitian=True)
        return np.linalg.solve(S.T @ Wi @ S + 1e-12 * np.trace(S.T @ Wi @ S) * np.eye(b), S.T @ Wi)
    raise ModelError("Unknown reconciliation.")


def proportions(how, S, Y, top, f=None, ch=None, bottom=None):
    B = Y[:, bottom]
    if how == "tdp":
        p = np.nanmean(B / Y[:, [top]], 0)
    elif how == "tdh":
        p = B.mean(0) / Y[:, top].mean()
    return p / p.sum()


def reconcile(how, F, S, E, Y, ch, bottom, top, G0=None, mids=None):
    """F: horizons x series. Returns coherent forecasts of all series."""
    if how == "base":
        return F
    if how in ("tdp", "tdh"):
        return np.outer(F[:, top], proportions(how, S, Y, top, bottom=bottom)) @ S.T
    if how in ("tdf", "mo"):
        R = np.full_like(F, np.nan)
        start = [top] if how == "tdf" else mids
        for i in start:
            R[:, i] = F[:, i]

        def down(i):
            if i in ch:
                t = F[:, ch[i]].sum(1)
                for j in ch[i]:
                    R[:, j] = R[:, i] * F[:, j] / np.where(np.abs(t) > 1e-12, t, 1)
                    down(j)
        for i in start:
            down(i)
        return R[:, bottom] @ S.T
    if how == "avg":
        return np.mean([reconcile(k, F, S, E, Y, ch, bottom, top) for k in ("ols", "wlsv", "mint")], 0)
    if how == "erm":
        return F @ G0.T @ S.T
    return F @ gmat(how, S, E).T @ S.T


def erm(Fp, Ap, S, lam=None):
    """Reconciliation learned on past forecasts (Ben Taieb and Koo 2019): bottom-up plus a ridge correction that reads the incoherence of the base forecasts. Unbiased when the base is. Fp, Ap: cases x series."""
    if lam is None:                                                            # chosen on the later third of the cases
        c = max(4, len(Fp) * 2 // 3)
        g = [.01, .1, 1., 10., 100., 1e4]
        lam = min(g, key=lambda l: np.mean(((Ap[c:] - Fp[c:] @ erm(Fp[:c], Ap[:c], S, l).T @ S.T) / np.where(Ap.std(0) > 0, Ap.std(0), 1)) ** 2)) if len(Fp) > c + 2 else 10.
    G = gmat("bu", S, None)
    w = np.where(Ap.std(0) > 0, Ap.std(0), 1.)
    R = np.eye(len(S)) - S @ G                                                 # incoherence of the base forecasts
    X = Fp @ R.T
    Y = (Ap - Fp @ G.T @ S.T) / w
    Sw = S / w[:, None]
    n, m = X.shape
    D = np.linalg.solve(X.T @ X + lam * np.trace(X.T @ X) / m * np.eye(m), X.T @ (Y @ np.linalg.pinv(Sw).T))
    return G + D.T @ R


# ==================================================================== frequencies
def ladder(m):
    return [k for k in range(m, 0, -1) if m % k == 0]


def tsum(m):
    """Summing matrix of one cycle: rows from the whole cycle to single periods."""
    R = []
    for k in ladder(m):
        for i in range(m // k):
            r = np.zeros(m)
            r[i * k:(i + 1) * k] = 1
            R.append(r)
    return np.array(R)


def aggregate(y, k):
    n = len(y) // k * k
    return y[len(y) - n:].reshape(-1, k).sum(1)


def thief(y, H, m, fun, how="wlss"):
    """Athanasopoulos, Hyndman, Kourentzes and Petropoulos (2017). fun(z, h, season) -> mean, one-step fitted values.
    Returns forecasts by frequency before and after, and the one-step errors by frequency."""
    n = len(y) // m * m
    y = y[len(y) - n:]
    C = -(-H // m)                                                             # cycles ahead
    S = tsum(m)
    base, E = {}, {}
    for k in ladder(m):
        z = aggregate(y, k)
        f, fit = fun(z, C * m // k, m // k)
        base[k] = np.asarray(f, float)
        e = z - fit if fit is not None else np.diff(z, prepend=np.nan)
        e = e[np.isfinite(e)]
        E[k] = e
    v = []
    for k in ladder(m):
        v += [{"wlss": float(k), "ols": 1., "wlsv": max(np.mean(E[k] ** 2), 1e-12) if len(E[k]) else 1.}.get(how, float(k))] * (m // k)
    W = np.diag(1 / np.array(v))
    P = np.linalg.solve(S.T @ W @ S, S.T @ W)
    if how == "bu":
        P = np.hstack([np.zeros((m, len(S) - m)), np.eye(m)])
    F = np.vstack([base[k].reshape(C, m // k).T for k in ladder(m)])            # nodes x cycles
    R = S @ P @ F
    out, i = {}, 0
    for k in ladder(m):
        out[k] = R[i:i + m // k].T.ravel()
        i += m // k
    return base, out, E


def mapa(y, H, m, fun, how="mean", kmax=0):
    """Kourentzes, Petropoulos and Trapero (2014): forecasts of several frequencies, spread evenly and averaged; the season comes from the frequencies that carry it."""
    F, W = [], []
    for k in range(1, (kmax or m) + 1):
        if len(y) // k < max(8, 2 * m // k if m % k == 0 else 8):
            continue
        z = aggregate(y, k) / k
        s = m // k if m % k == 0 else 1
        f, _ = fun(z, -(-H // k), s)
        F.append(np.repeat(f, k)[:H])
        W.append(s > 1 or k == 1)
    F, W = np.array(F), np.array(W)
    if W.any() and not W.all():                                                # trend from all, season from those that see it
        a = F[W]
        lv = lambda M: np.convolve(np.pad(M, (m // 2, m // 2), mode="edge"), np.ones(m) / m, "valid")[:H] if m > 1 else M
        T = np.mean([lv(f) for f in F], 0)
        Se = np.mean([f - lv(f) for f in a], 0) if how == "mean" else np.median([f - lv(f) for f in a], 0)
        return T + Se, F
    return (F.mean(0) if how == "mean" else np.median(F, 0)), F


def adida(y, H, k, fun):
    """Nikolopoulos et al. (2011): add up k periods, forecast, spread by the recent profile."""
    z = aggregate(y, k)
    f, _ = fun(z, -(-H // k), 1)
    n = len(z)
    r = y[len(y) - n * k:].reshape(-1, k)[-max(3, min(n, 8)):]
    p = r.mean(0)
    p = p / p.sum() if (p >= 0).all() and p.sum() > 0 else np.full(k, 1 / k)
    return (np.outer(f, p)).ravel()[:H]
