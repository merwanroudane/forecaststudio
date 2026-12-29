"""How good are the forecasts? Point, interval and density criteria, by horizon, with tests against rivals.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from scipy import stats
from . import fceval as fe
from .fc import TAUS, interval

W = np.gradient(TAUS)
W = W / W.sum()


def basis(y, s, ends):
    """Mean absolute and squared change (seasonal, when there is a season) before each origin: the scales of MASE and RMSSE."""
    s = s if s > 1 and len(y) > 2 * s else 1
    d = np.abs(y[s:] - y[:-s])
    a = np.array([d[:max(e - s, 1)].mean() for e in ends])
    b = np.array([(d[:max(e - s, 1)] ** 2).mean() for e in ends])
    return np.maximum(a, 1e-300), np.maximum(b, 1e-300)


def pinball(Q, A):
    """CRPS from quantiles: twice the mean pinball loss. Q: ... x taus, A: ..."""
    e = A[..., None] - Q
    return 2 * (np.maximum(TAUS * e, (TAUS - 1) * e) * W).sum(-1)


def pit(Q, A):
    """Position of the outcome in the forecast distribution."""
    out = np.full(A.shape, np.nan)
    for i in np.ndindex(A.shape):
        if np.isfinite(A[i]) and np.isfinite(Q[i]).all():
            q = Q[i]
            out[i] = np.interp(A[i], np.maximum.accumulate(q) + np.arange(len(q)) * 1e-12 * (1 + abs(q).max()), TAUS)
    return out


def point(F, A, last, a, b, h=None):
    """All point criteria, over all horizons or one."""
    if h is not None:
        F, A = F[:, h:h + 1], A[:, h:h + 1]
    H = F.shape[1]
    i = np.isfinite(F) & np.isfinite(A)
    L = np.repeat(last[:, None], H, 1)
    d = fe.criteria(A[i], F[i], L[i])
    e = A - F
    with np.errstate(all="ignore"):
        d["MASE"] = float(np.nanmean(np.abs(e) / a[:, None]))
        d["RMSSE"] = float(np.sqrt(np.nanmean(e ** 2 / b[:, None])))
    d["Relative absolute error of the median"] = float(np.nanmedian(np.abs(e)) / max(np.nanmedian(np.abs(A - L)), 1e-300))
    return d


def density(Q, A, a, level=95):
    """Interval and density criteria."""
    lo, hi = interval(Q.reshape(-1, len(TAUS)), level)
    lo, hi = lo.reshape(A.shape), hi.reshape(A.shape)
    ok = np.isfinite(A) & np.isfinite(lo)
    al = 1 - level / 100
    ins = (A >= lo) & (A <= hi)
    c = pinball(Q, A)
    sc = np.repeat(a[:, None], A.shape[1], 1)
    return {"Coverage, %": 100 * ins[ok].mean() if ok.any() else np.nan, "Mean width": np.mean((hi - lo)[ok]) if ok.any() else np.nan, "Interval score (Winkler)": np.mean(fe.winkler(A[ok], lo[ok], hi[ok], al)) if ok.any() else np.nan,
            "Mean scaled interval score": np.mean(fe.winkler(A[ok], lo[ok], hi[ok], al) / sc[ok]) if ok.any() else np.nan, "CRPS": np.nanmean(c[ok]) if ok.any() else np.nan, "Scaled CRPS": np.nanmean(c[ok] / sc[ok]) if ok.any() else np.nan}


def coverages(Q, A, levels=(50, 60, 70, 80, 90, 95, 99)):
    r = []
    for l in levels:
        lo, hi = interval(Q.reshape(-1, len(TAUS)), l)
        a = A.ravel()
        ok = np.isfinite(a) & np.isfinite(lo)
        r.append(100 * np.mean((a[ok] >= lo[ok]) & (a[ok] <= hi[ok])) if ok.any() else np.nan)
    return np.array(levels), np.array(r)


def dm(l1, l2, h=1):
    """Diebold and Mariano (1995) with the correction of Harvey, Leybourne and Newbold (1997). Negative: the first forecast has the smaller loss."""
    d = l1 - l2
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 4 or np.ptp(d) < 1e-300:
        return np.nan, np.nan
    v = fe._lrv(d, h)
    if v <= 0:
        v = d.var()
    s = d.mean() / np.sqrt(v / n) * np.sqrt(max((n + 1 - 2 * h + h * (h - 1) / n) / n, .05))
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))


def losses(F, A, how="sq"):
    e = A - F
    L = e ** 2 if how == "sq" else np.abs(e)
    return np.nanmean(L, 1)
