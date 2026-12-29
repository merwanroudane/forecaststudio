"""Many methods on the same past dates: ranking, combinations, tests, final forecast.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import time
import numpy as np
from scipy import stats
from . import fc, score as sc
from .base import ModelError
from .fc import METHODS, Data, Track

FAST = "naive snaive drift mean ses holt hw theta dotm ets autoarima arima stlf comb scum tslm ar ridge knn elm lgbm rf".split()
COMBO = {"mean": "Mean of all", "median": "Median of all", "trim": "Trimmed mean", "imse": "Weights by past accuracy", "best3": "Mean of the three best so far", "best": "The best so far"}


def applies(m, y, s, haveX):
    """Can the method work on this series?"""
    if len(y) < max(m.minn, 8) * 1.3 or (m.pos and (y <= 0).any()) or m.x == 2 or "sys" in m.tags:
        return False
    if m.key in ("snaive", "hw", "sarima", "stlf", "dhr") and s < 2:
        return False
    if m.key in ("croston", "ingarch"):
        return float((y == 0).mean()) > .1 and (y >= 0).all()
    if m.key in ("growth", "bass", "grey", "har", "lppls", "sde"):
        return False
    return True


def sets(y, s, haveX, slow=1):
    """Methods by family, the quick ones first."""
    L = {k: m for k, m in METHODS.items() if applies(m, y, s, haveX) and m.slow <= slow}
    return L


def go(y, d, H, keys, k, step, trans, seas, moving, xhow, preset, budget, cb=lambda a, t="": None):
    """Every method from the same dates. Methods that do not fit into the time are left out and named."""
    n = len(y)
    E = fc.origins(n, H, k, step, max(12, 2 * d.s if d.s > 1 and n > 4 * d.s else 12, moving))
    t0, R, out = time.time(), {}, {}
    for j, q in enumerate(keys):
        m = METHODS[q]
        if time.time() - t0 > budget:
            out[q] = "time"
            continue
        cb(j / len(keys), m.name)
        plain = m.fam in ("comp", "vol", "fm") or m.key in ("hygarch", "hyhar") or "raw" in m.tags or m.key in ("croston", "ingarch")
        a, b = ("none", "none") if plain else (trans, "none" if m.can["season"] else seas)
        o = {v.n: v.value(preset) for v in m.opts}
        t1 = time.time()
        try:
            r = fc.once(m, y, H, Data(d.s, d.X if m.x else None, fc.future(d.X, d.xn, H, xhow, d.s, d.Xf) if m.x and d.X is not None else None, d.xn if m.x else [], d.t, d.tf, d.seed, None, None, False, d.freq), o, a, b)
            t2 = time.time() - t1
            if t2 * len(E) > max(8., budget - (time.time() - t0)):
                out[q] = "time"
                continue
            tr = fc.backtest(m, y, H, Data(d.s, d.X if m.x else None, d.Xf, d.xn if m.x else [], d.t, None, d.seed, None, None, False, d.freq), o, a, b, at=E, moving=moving, xhow=xhow, refit=m.fam not in ("dl", "hyb") and o.get("tune", "no") == "no")
            if len(tr.ends) < len(E):
                out[q] = "dates"
                continue
            R[q] = (r, tr, time.time() - t1)
        except (ModelError, np.linalg.LinAlgError, ValueError, IndexError, FloatingPointError, ZeroDivisionError, OverflowError, TypeError, KeyError, AttributeError) as e:
            out[q] = str(e)[:140] if isinstance(e, ModelError) else type(e).__name__
    if len(R) < 2:
        raise ModelError("Fewer than two methods could be tested. Give more time, fewer dates or a longer series.")
    return E, R, out


def weights(E, A, F, how):
    """Weights at every origin from errors that were already known there. F: methods x origins x horizons."""
    K, O, H = F.shape
    W = np.full((O + 1, K), 1 / K)
    e2 = (A[None] - F) ** 2
    ends = np.r_[E, E[-1] + 10 ** 9]
    for i in range(O + 1):
        kn = (E[:, None] + np.arange(1, H + 1)) <= ends[i]
        kn &= np.isfinite(A)
        if kn.any(1).sum() < 3:
            continue
        m = np.array([e2[q][kn].mean() for q in range(K)])
        if how == "imse":
            w = 1 / np.maximum(m, 1e-300)
        else:
            w = np.zeros(K)
            w[np.argsort(m)[:3 if how == "best3" else 1]] = 1
        W[i] = w / w.sum()
    return W


def combos(E, R, y, H):
    """Combinations with weights that use only the past."""
    ks = list(R)
    F = np.array([R[k][1].F for k in ks])
    f = np.array([R[k][0].mean for k in ks])
    A, last = R[ks[0]][1].A, R[ks[0]][1].last
    out = {}
    for c in COMBO:
        if c == "mean":
            G, g, w = F.mean(0), f.mean(0), np.full(len(ks), 1 / len(ks))
        elif c == "median":
            G, g, w = np.median(F, 0), np.median(f, 0), None
        elif c == "trim":
            G, g, w = stats.trim_mean(F, .2, 0), stats.trim_mean(f, .2, 0), None
        else:
            W = weights(E, A, F, c)
            G, g, w = np.einsum("ok,koh->oh", W[:-1], F), W[-1] @ f, W[-1]
        out[c] = (g, Track(E, G, A, None, last), w)
    return out


def ranking(R, C, y, s, level=95):
    """Criteria for methods and combinations."""
    rows = []
    for kind, D in (("m", R), ("c", C)):
        for k, v in D.items():
            tr = v[1]
            sa, sb = sc.basis(y, s, tr.ends)
            p = sc.point(tr.F, tr.A, tr.last, sa, sb)
            Q = tr.Q if tr.Q is not None else fc.pastq(tr)
            q = sc.density(Q, tr.A, sa, level) if np.isfinite(Q).any() else {}
            rows.append((kind, k, p, q, v[2] if kind == "m" else 0.))
    return rows


def friedman(L):
    """L: origins x methods. Mean ranks, Friedman's test and the critical distance of Nemenyi."""
    N, K = L.shape
    r = np.apply_along_axis(stats.rankdata, 1, L)
    mr = r.mean(0)
    s = 12 * N / (K * (K + 1)) * ((mr - (K + 1) / 2) ** 2).sum()
    cd = stats.studentized_range.ppf(.95, K, 1000) / np.sqrt(2) * np.sqrt(K * (K + 1) / (6 * N))
    return mr, float(s), float(stats.chi2.sf(s, K - 1)), float(cd)


def dmmat(F, A, h):
    K = len(F)
    P = np.full((K, K), np.nan)
    for i in range(K):
        for j in range(K):
            if i != j:
                s, p = sc.dm(sc.losses(F[i], A), sc.losses(F[j], A), h)
                if np.isfinite(s):
                    P[i, j] = p / 2 if s < 0 else 1 - p / 2
    return P
