"""General-to-specific modelling of the mean and of the logarithm of the variance (Hendry and Richard 1982; Hoover and Perez 1999; Sucarrat and Escribano 2012; Pretis, Reade and Sucarrat 2018)."""
import math
import numpy as np
from scipy import special, stats
from .base import ModelError

IC = {"sc": "Schwarz", "aic": "Akaike", "aicc": "Akaike, small samples", "hq": "Hannan-Quinn"}
VC = {"ols": "Usual", "hc": "White", "nw": "Newey-West"}


def ljung(e, L):
    n = len(e)
    u = e - e.mean()
    r = np.array([u[j:] @ u[:n - j] for j in range(1, L + 1)]) / (u @ u)
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, L + 1)))
    return Q, special.chdtrc(L, Q)


class Est:
    """Least squares with cached moments. e0: residuals of the mean when y is the log of their squares."""

    def __init__(s, y, X, vc="ols", ic="sc", ar=None, arch=None, jb=None, e0=None):
        s.y, s.X, s.vc, s.ic, s.ar, s.arch, s.jb, s.e0 = y, X, vc, ic, ar, arch, jb, e0
        s.n, s.sc = len(y), np.sqrt((X ** 2).sum(0))
        s.A = X / s.sc
        s.G, s.g, s.yy = s.A.T @ s.A, s.A.T @ y, float(y @ y)
        s.memo, s.count = {}, 0

    def __call__(s, ix):
        ix = tuple(sorted(ix))
        if ix in s.memo:
            return s.memo[ix]
        s.count += 1
        n, k, ii = s.n, len(ix), list(ix)
        if n - k < 2:
            raise ModelError(f"The general model has {k} terms for {n} periods. Use fewer regressors or fewer lags.")
        if k:
            P = np.linalg.inv(s.G[np.ix_(ii, ii)])
            b = P @ s.g[ii]
            A = s.A[:, ii]
            e = s.y - A @ b
        else:
            P, b, A, e = np.zeros((0, 0)), np.zeros(0), np.zeros((n, 0)), s.y
        rss = float(e @ e)
        s2 = rss / (n - k)
        V = P * s2
        if s.vc != "ols" and k:
            u = A * e[:, None]
            S = u.T @ u
            if s.vc == "nw":
                L = int(round(n ** .25))
                for l in range(1, L + 1):
                    g = u[l:].T @ u[:-l]
                    S += (1 - l / (L + 1)) * (g + g.T)
            V = P @ S @ P
        se = np.sqrt(np.maximum(np.diag(V), 0))
        with np.errstate(all="ignore"):
            p = 2 * special.stdtr(n - k, -np.abs(b / se))
        z = e
        if s.e0 is None:
            ll = -n * math.log(2 * s2 * math.pi) / 2 - rss / (2 * s2)
        else:
            h = np.exp(s.y - e) * np.mean(np.exp(e))
            z = s.e0 / np.sqrt(h)
            ll = -.5 * (n * math.log(2 * math.pi) + np.log(h).sum() + (z ** 2).sum())
        ok = True
        if s.ar:
            ok = ljung(z, s.ar[0])[1] > s.ar[1]
        if ok and s.arch:
            ok = ljung(z ** 2, s.arch[0])[1] > s.arch[1]
        if ok and s.jb:
            ok = stats.jarque_bera(z)[1] > s.jb
        pen = {"sc": k * math.log(n) / n, "aic": 2 * k / n, "aicc": 2 * k / max(n - k - 1, 1), "hq": 2 * k * math.log(math.log(n)) / n}[s.ic]
        r = dict(ix=ii, b=b / s.sc[ii], se=se / s.sc[ii], p=p, V=V, bs=b, ll=ll, k=k, ic=-2 * ll / n + pen, ok=bool(ok), e=e, s2=s2, z=z, rss=rss)
        s.memo[ix] = r
        return r


def search(E, p=.05, wald=None, pet=True, keep=(), gum=False, one=True, empty=False, most=None, cb=None):
    """All paths that start from a regressor not significant in the general model. Returns the final model, the paths and the terminal models."""
    K = E.X.shape[1]
    wald = p if wald is None else wald
    keep = list(keep)
    kp = set(keep)
    G = E(range(K))
    out = dict(gum=G, paths=[], term=[], msg=[], best=None)
    T = []

    def add(ix, how):
        ix = sorted(ix)
        for a in T:
            if a[0] == ix:
                return
        T.append((ix, how))
    if not G["ok"]:
        out["msg"].append("The general model does not pass the residual tests, so no search was made.")
        return out
    ins = [i for i in range(K) if G["p"][i] > p and i not in kp]
    if not ins or gum or len(kp) == K:
        T.append((list(range(K)), "General model"))

    def petok(d):
        if not pet or not d:
            return True
        d = sorted(d)
        q = G["bs"][d]
        return special.chdtrc(len(d), float(q @ np.linalg.solve(G["V"][np.ix_(d, d)], q))) > wald
    if one and ins:
        a = [i for i in range(K) if i not in ins]
        if E(a)["ok"]:
            if petok(ins):
                T.append((a, "All at once"))
            else:
                out["msg"].append("Dropping all the insignificant terms at once was rejected by the joint test.")
    if empty and E(keep)["ok"]:
        add(keep, "Kept terms only")
    use = ins
    if most is not None and most < len(ins):
        use = sorted(sorted(ins, key=lambda i: -G["p"][i])[:most])
    for w, i in enumerate(use):
        D, Kp, last, path = [j for j in range(K) if j not in kp and j != i], set(kp), i, [(i, "dropped")]
        while True:
            r = E(D + list(Kp))
            if not r["ok"]:
                if last in Kp:
                    break
                Kp.add(last)
                D = [j for j in D if j != last]
                path.append((last, "put back, residual tests"))
                continue
            if not D:
                break
            pv = dict(zip(r["ix"], r["p"]))
            j = max(D, key=lambda a: pv[a])
            if pv[j] <= p:
                break
            if petok([a for a in range(K) if a not in kp and a not in D] + [j]):
                D, last = [a for a in D if a != j], j
                path.append((j, "dropped"))
            else:
                D = [a for a in D if a != j]
                Kp.add(j)
                last = j
                path.append((j, "kept, joint test"))
        s = sorted(set(D) | Kp)
        add(s, f"Path {len(out['paths']) + 1}")
        out["paths"].append((path, s))
        if cb:
            cb((w + 1) / len(use))
    out["term"] = [dict(ix=a, how=h, r=E(a)) for a, h in T]
    if T:
        out["best"] = min(out["term"], key=lambda a: a["r"]["ic"])
    out["count"] = E.count
    return out


def frequency(y, X, p, keep, B=200, seed=1, block=None, **k):
    """How often each term survives when the search is repeated on samples made of blocks of periods, without the residual tests."""
    n, K = X.shape
    rng = np.random.default_rng(seed)
    L = block or max(1, round(1.5 * n ** (1 / 3)))
    c, m, size = np.zeros(K), 0, []
    for _ in range(B):
        i = (rng.integers(0, n - L + 1, -(-n // L))[:, None] + np.arange(L)).ravel()[:n]
        try:
            r = search(Est(y[i], X[i], k.get("vc", "ols"), k.get("ic", "sc")), p, k.get("wald"), k.get("pet", True), keep)
        except np.linalg.LinAlgError:
            continue
        if r["best"]:
            c[r["best"]["ix"]] += 1
            size.append(len(r["best"]["ix"]))
            m += 1
    return c / max(m, 1), m, L, size


def gauge(X, keep, p, B=200, seed=1, **k):
    """Share of irrelevant terms that the same search keeps when the dependent variable is pure noise."""
    n, K = X.shape
    rng = np.random.default_rng(seed)
    f = [i for i in range(K) if i not in set(keep)]
    v = []
    for _ in range(B):
        r = search(Est(rng.standard_normal(n), X, k.get("vc", "ols"), k.get("ic", "sc")), p, k.get("wald"), k.get("pet", True), keep)
        v.append(len(set(r["best"]["ix"]) - set(keep)) / max(len(f), 1))
    return float(np.mean(v)), len(f)


def logvar(e, arch=1, asym=0, ewma=(), Xv=None, names=()):
    """log e² on its lags, its lags after falls, logs of moving averages of e² and other series."""
    e2 = e ** 2
    z = e2 == 0
    q = np.quantile(e2[~z] if z.any() else e2, .1)
    e2 = np.where(z, q, e2)
    l = np.log(e2)
    n = len(e)
    C, N = [np.ones(n)], ["Constant"]
    lag = lambda v, k: np.r_[np.full(k, np.nan), v[:n - k]]
    for k in range(1, arch + 1):
        C.append(lag(l, k))
        N.append(f"log e²(-{k})")
    for k in range(1, asym + 1):
        C.append(lag(l * (e < 0), k))
        N.append(f"log e²(-{k}), after a fall")
    for w in ewma:
        a = np.convolve(e ** 2, np.ones(w) / w)[:n]
        a[:w - 1] = np.nan
        a = np.where(a == 0, q, a)
        C.append(lag(np.log(a), 1))
        N.append(f"log of the mean of e² over {w} periods")
    if Xv is not None and Xv.shape[1]:
        C += list(Xv.T)
        N += list(names)
    X = np.column_stack(C)
    ok = np.isfinite(X).all(1)
    return l[ok], X[ok], N, np.flatnonzero(ok), e[ok]


def outsample(y, X, b0, b1, h):
    """One-step errors of the last h periods, coefficients updated each period: general and final model, constant alone."""
    n = len(y)
    E = np.empty((h, 3))
    F = np.empty((h, 3))
    for j, t in enumerate(range(n - h, n)):
        for i, ix in enumerate((b0, b1)):
            b = np.linalg.lstsq(X[:t][:, ix], y[:t], rcond=None)[0] if len(ix) else np.zeros(0)
            F[j, i] = X[t, ix] @ b
        F[j, 2] = y[:t].mean()
        E[j] = y[t] - F[j]
    return E, F
