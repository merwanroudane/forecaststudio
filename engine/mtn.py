"""Multiple-threshold asymmetric ARDL: partitions of the changes, estimated thresholds, number of thresholds, effects of each regime."""
import numpy as np
from scipy import stats
from . import ardl as A, nk
from .base import ModelError

NAMES = {1: "linear", 2: "rises and falls", 3: "terciles", 4: "quartiles", 5: "quintiles", 10: "deciles", 20: "20 bands"}


# ================================================================ partitions
def quantcuts(x, probs):
    """Thresholds at quantiles of the changes, the definition of centile in Stata (Weibull)."""
    c = np.unique(np.quantile(np.diff(x), np.asarray(probs, float), method="weibull"))
    return [float(a) for a in c]


def check(x, cuts, least=3):
    """Number of changes in every band, from the smallest changes to the largest."""
    d = np.diff(x)
    n = np.histogram(d, np.r_[-np.inf, np.nextafter(np.asarray(cuts, float), np.inf), np.inf])[0]
    if (n < least).any():
        raise ModelError(f"One band holds only {n.min()} changes. Use fewer bands or other thresholds. Changes in each band: {', '.join(map(str, n))}.")
    return n


class Finder:
    """Search of thresholds for one variable inside the whole error correction form, with the lags of a model."""

    def __init__(self, M, src, trim=.1, ng=60):
        self.M, self.src = M, src
        self.m0, self.q = nk._linmodel(M, src, [])
        self.x = M.X[:, src]
        self.dx = np.diff(self.x)
        self.least = max(3, int(np.ceil(trim * len(self.dx))))
        self.g = nk.gridof(self.x, trim, ng)
        self.G = np.stack([self.block(c) for c in self.g])
        m = self.m0
        X0 = m.Z[:, [i for i in range(m.ls.k) if i != 0 and i not in m.ldy]]
        self.X0 = X0 / np.maximum(np.sqrt((X0 ** 2).sum(0)), 1e-300)

    def block(self, c):
        b = nk._block(self.m0, np.r_[0, np.cumsum(np.where(self.dx <= c, self.dx, 0))], self.q)
        return b / np.maximum(np.sqrt((b ** 2).sum(0)), 1e-300)

    def allowed(self, have):
        """Grid points that leave enough changes in every band next to the thresholds already chosen."""
        ok = []
        for i, c in enumerate(self.g):
            e = np.sort(np.r_[-np.inf, have, c, np.inf])
            n = [((self.dx > a) & (self.dx <= b)).sum() for a, b in zip(e[:-1], e[1:])]
            if min(n) >= self.least:
                ok.append(i)
        return np.array(ok, int)

    def profile(self, Y, have, ix):
        X0 = np.ascontiguousarray(np.column_stack([self.X0] + [self.block(c) for c in have]))
        return nk._profile(*nk._pieces(self.m0, Y), X0, np.ascontiguousarray(self.G[ix]), 0)

    def ssr(self, have, Y=None):
        R, b0 = self.profile(self.M.y[None] if Y is None else Y, list(have), np.array([0]))
        return b0

    def search(self, n):
        """n thresholds: all pairs for two, one after another beyond, then each one estimated again given the others."""
        y, best, path = self.M.y[None], [], []
        for k in range(n):
            ix = self.allowed(best)
            if not len(ix):
                raise ModelError(f"No place is left for threshold {k + 1}: every band needs {self.least} changes. Use a smaller trimming or fewer thresholds.")
            R = self.profile(y, best, ix)[0][0]
            best = best + [float(self.g[ix[int(np.nanargmin(R))]])]
            path.append((self.g[ix], R))
            if k == 1:                                      # two at a time
                S = (np.inf, None)
                for a in range(len(self.g)):
                    jx = self.allowed([self.g[a]])
                    jx = jx[jx > a]
                    if len(jx):
                        r = self.profile(y, [self.g[a]], jx)[0][0]
                        i = int(np.nanargmin(r))
                        if r[i] < S[0]:
                            S = r[i], [float(self.g[a]), float(self.g[jx[i]])]
                if S[1]:
                    best = S[1]
            for _ in range(10 if k > 1 else 0):
                old = list(best)
                for i in range(len(best)):
                    o = best[:i] + best[i + 1:]
                    ix = self.allowed(o)
                    if len(ix):
                        r = self.profile(y, o, ix)[0][0]
                        best[i] = float(self.g[ix[int(np.nanargmin(r))]])
                if old == best:
                    break
        best = sorted(best)
        prof = []
        for i in range(n):                                  # likelihood ratio of each threshold given the others
            o = best[:i] + best[i + 1:]
            ix = self.allowed(o)
            r = self.profile(y, o, ix)[0][0]
            prof.append((self.g[ix], self.m0.n * (r - np.nanmin(r)) / np.nanmin(r)))
        return best, prof

    def sequence(self, Y, top):
        """Smallest SSR with 0, 1, ... top thresholds, chosen one after another in every sample."""
        S = np.full((len(Y), top + 1), np.nan)

        def go(rows, have, l):
            ix = self.allowed(have)
            if not len(ix):
                return
            R, b0 = self.profile(Y[rows], have, ix)
            S[rows, l] = b0
            a = np.nanargmin(np.where(np.isfinite(R), R, np.inf), 1)
            if l == top - 1:
                S[rows, top] = R[np.arange(len(rows)), a]
                return
            for i in np.unique(a):
                go(rows[a == i], have + [float(self.g[ix[i]])], l + 1)
        go(np.arange(len(Y)), [], 0)
        return S


def number(M, src, top=2, trim=.1, ng=40, reps=199, seed=1, how="wild", blk=0, cb=None):
    """How many thresholds? sup F tests of l against l + 1 thresholds. The samples come from the model with l thresholds, and the search is repeated in each."""
    f, R = Finder(M, src, trim, ng), []
    s = f.sequence(M.y[None], top)[0]
    rng = np.random.default_rng(seed)
    for l in range(top):
        if not np.isfinite(s[l + 1]):
            break
        cuts = f.search(l)[0] if l else []
        m = nk._linmodel(M, src, cuts)[0]
        b, e = nk._resid(m, None)
        IX, S = A.draws(m.n, reps, how, blk, rng)
        Y = nk._ysim(m.y, m.W, m.F, m.case, m.p, m.q, m.start, m.l0, b, e, IX, S)
        D = f.sequence(Y, l + 1)
        d = m.n * (D[:, l] - D[:, l + 1]) / D[:, l + 1]
        d = d[np.isfinite(d)]
        o = float(m.n * (s[l] - s[l + 1]) / s[l + 1])
        R.append(dict(l=l, F=o, p=float((1 + (d >= o).sum()) / (1 + len(d))), cv=np.quantile(d, [.9, .95, .99]), draws=d))
        if cb:
            cb((l + 1) / top)
    return R


def compare(M, src, sizes=(1, 2, 3, 4, 5, 10, 20), extra=None, ic="bic"):
    """The same lags with different partitions of the changes of one variable, on one sample."""
    R, x = [], M.X[:, src]
    L = [(NAMES.get(k, f"{k} bands"), [] if k == 1 else [0.] if k == 2 else quantcuts(x, np.arange(1, k) / k)) for k in sizes] + ([extra] if extra else [])
    for n, c in L:
        try:
            m = nk._linmodel(M, src, c)[0]
        except (ModelError, np.linalg.LinAlgError):
            continue
        if m.ls.df < 8:
            continue
        J = [j for j in range(m.m) if m.src[j] == src]
        g, w = m.ls, None
        if len(J) > 1:
            w = g.wald(np.array([g.pick([1 + a])[0] - g.pick([1 + b])[0] for a, b in zip(J[:-1], J[1:])]))
        s = m.tests()
        R.append(dict(name=n, bands=len(c) + 1, k=g.k, ssr=g.ssr, ar2=g.ar2, **g.ic(), p=w["p"] if w else np.nan, F=s["F"], t=s["t"], phi=float(g.b[0]), lr=[a["b"] for a in m.longrun()[:m.m] if a["name"] in [m.names[j] for j in J]], chosen=bool(extra) and n == extra[0]))
    return R


# ================================================================ effects of the regimes
def strength(r):
    r = abs(r)
    return "" if not np.isfinite(r) else "strong" if r > 2 else "moderate" if r > 1.5 else "mild" if r > 1.1 else "near symmetric"


def effects(M, level=.95):
    """Long-run, short-run and first-period effect of each regime of every split variable."""
    L, g, R = {r["name"]: r for r in M.longrun(level)}, M.ls, []
    for v, J in M.pairs():
        big = max(abs(L[M.names[j]]["b"]) for j in J)
        for j in J:
            a = M.ldw[j]
            s = g.pick(a).sum(0) if a else None
            r = L[M.names[j]]
            R.append(dict(var=v, part=M.names[j], b=r["b"], se=r["se"], p=r["p"], lo=r["lo"], hi=r["hi"], rel=abs(r["b"]) / big if big else np.nan,
                          sr=float(s @ g.b) if a else np.nan, srse=float(np.sqrt(max(s @ g.V @ s, 0))) if a else np.nan, imp=float(g.b[a[0]]) if a and not M.uncond else np.nan, impse=float(g.se[a[0]]) if a and not M.uncond else np.nan))
    return R


def groups(M):
    """Joint tests on the regimes of each split variable."""
    g, R = M.ls, []
    L = {r["name"]: r["b"] for r in M.longrun()}
    for v, J in M.pairs():
        dx = np.diff(M.X[:, M.src[J[0]]])
        mean = {j: dx[(dx > M.lo[j]) & (dx <= M.hi[j])].mean() if ((dx > M.lo[j]) & (dx <= M.hi[j])).any() else 0. for j in J}
        up, dn = [j for j in J if mean[j] > 0], [j for j in J if mean[j] <= 0]
        lv = lambda j: g.pick([1 + j])[0]
        su = lambda j: g.pick(M.ldw[j]).sum(0)
        eq = lambda f, q: np.array([f(a) - f(b) for a, b in zip(q[:-1], q[1:])])
        short = all(M.ldw[j] for j in J)
        T = [("Long run: all regimes equal", eq(lv, J)), ("Long run: no regime has an effect", np.array([lv(j) for j in J]))]
        if len(up) > 1:
            T.append(("Long run: regimes of rising values equal", eq(lv, up)))
        if len(dn) > 1:
            T.append(("Long run: regimes of falling values equal", eq(lv, dn)))
        if up and dn:
            T.append(("Long run: average of the rises = average of the falls", (np.mean([lv(j) for j in up], 0) - np.mean([lv(j) for j in dn], 0))[None]))
        T.append(("Long run: largest changes = smallest changes", (lv(J[0]) - lv(J[-1]))[None]))
        if short:
            T.append(("Short run: all sums equal", eq(su, J)))
            T.append(("Short run: largest changes = smallest changes", (su(J[0]) - su(J[-1]))[None]))
            if not M.uncond:
                im = lambda j: g.pick(M.ldw[j][:1])[0]
                T.append(("First period: all regimes equal", eq(im, J)))
            T.append(("Long run and short run: all regimes equal", np.vstack([eq(lv, J), eq(su, J)])))
        for n, Q in T:
            w = g.wald(Q)
            R.append(dict(var=v, null=n, F=w["F"], chi2=w["chi2"], df=w["df"], p=w["p"]))
        b = {j: L[M.names[j]] for j in J}
        hi, lo = max(J, key=lambda j: abs(b[j])), min(J, key=lambda j: abs(b[j]))
        R.append(dict(var=v, null="ratio", hi=M.names[hi], lo=M.names[lo], ratio=abs(b[hi] / b[lo]) if b[lo] else np.nan, up=len(up), dn=len(dn)))
    return R


def pairwise(M, src, what="long"):
    """All differences between two regimes: matrix of differences, p-values and Holm-adjusted p-values."""
    g, J = M.ls, [j for j in range(M.m) if M.src[j] == src]
    f = (lambda j: g.pick([1 + j])[0]) if what == "long" else (lambda j: g.pick(M.ldw[j]).sum(0))
    L = [r["b"] for r in M.longrun()[:M.m]]
    n = len(J)
    D, P = np.zeros((n, n)), np.full((n, n), np.nan)
    pos, pv = [], []
    for a in range(n):
        for b in range(a + 1, n):
            r = f(J[a]) - f(J[b])
            D[a, b] = L[J[a]] - L[J[b]] if what == "long" else r @ g.b
            D[b, a] = -D[a, b]
            pos.append((a, b))
            pv.append(g.wald(r)["p"])
    H = np.full((n, n), np.nan)
    o = np.argsort(pv)
    run = 0.
    for i, k in enumerate(o):
        run = max(run, min(1., (len(pv) - i) * pv[k]))
        H[pos[k]] = H[pos[k][::-1]] = run
        P[pos[k]] = P[pos[k][::-1]] = pv[k]
    return [M.names[j] for j in J], D, P, H
