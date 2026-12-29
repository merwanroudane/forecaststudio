"""Fuzzy time series: intervals, fuzzy sets, relations between sets, weights, high orders, seasons, probabilities, richer sets.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from scipy import stats
from .arima import ndiffs, nsdiffs
from .base import ModelError
from .fc import B, F, Fc, I, S, method

PART = {"grid": "Equal length", "avg": "Average-based length (Huarng)", "dist": "Distribution-based length (Huarng)", "ratio": "Ratio-based: longer for larger values", "freq": "Equal frequency", "dense": "Split where values are dense",
        "ent": "Entropy (minimum description)", "km": "k-means", "fcm": "Fuzzy c-means", "gk": "Gaussian mixture", "sub": "Subtractive clustering", "som": "Self-organising map"}
MF = {"tri": "Triangular", "trap": "Trapezoidal", "gauss": "Gaussian", "bell": "Bell"}
VAR = {"auto": "Chosen by tests", "lev": "The level", "dif": "The change from one period to the next", "pct": "The percentage change", "sdif": "The change from the same season"}


# ==================================================================== intervals
def _pad(a, b, k):
    r = b - a
    return a - .05 * r, b + .05 * r


def fcm(x, k, m=2., it=200, seed=1):
    """Fuzzy c-means. x: n x d. Returns centres and memberships."""
    x = np.asarray(x, float).reshape(len(x), -1)
    r = np.random.default_rng(seed)
    C = np.quantile(x, (np.arange(k) + .5) / k, axis=0) if x.shape[1] == 1 else x[r.choice(len(x), k, replace=False)]
    for _ in range(it):
        U = umem(x, C, m)
        W = U ** m
        N = W.T @ x / W.sum(0)[:, None]
        if np.abs(N - C).max() < 1e-7 * (np.abs(C).max() + 1e-12):
            break
        C = N
    return C, umem(x, C, m)


def umem(x, C, m=2.):
    D = ((np.asarray(x, float).reshape(len(x), -1)[:, None] - C[None]) ** 2).sum(-1) + 1e-300
    P = (D / D.min(1, keepdims=True)) ** (-1 / (m - 1))
    return P / P.sum(1, keepdims=True)


def validity(x, C, U, m=2.):
    """Partition coefficient, partition entropy, Xie and Beni."""
    x = np.asarray(x, float).reshape(len(x), -1)
    D = ((x[:, None] - C[None]) ** 2).sum(-1)
    s = min((((C[i] - C[j]) ** 2).sum() for i in range(len(C)) for j in range(i)), default=np.nan)
    return (U ** 2).sum() / len(x), -(U * np.log(np.maximum(U, 1e-300))).sum() / len(x), (U ** m * D).sum() / (len(x) * s) if s else np.nan


def subtract(x, ra=.5, eps=.15):
    """Chiu (1994): potentials; ra as a share of the range."""
    x = np.asarray(x, float)
    r = np.ptp(x) or 1.
    z = (x - x.min()) / r
    P = np.exp(-4 / ra ** 2 * (z[:, None] - z[None]) ** 2).sum(1)
    p0, C = P.max(), []
    while len(C) < 40:
        i = int(np.argmax(P))
        if P[i] < eps * p0:
            break
        C.append(x[i])
        P = P - P[i] * np.exp(-4 / (1.5 * ra) ** 2 * (z - z[i]) ** 2)
    return np.sort(C)


def huarng(x, how="avg"):
    """Length of the intervals from the mean absolute change: half the mean (average) or the largest base length exceeded by half the changes (distribution)."""
    d = np.abs(np.diff(x))
    m = d.mean()
    if m <= 0:
        return np.ptp(x) / 7 or 1.
    v = m / 2 if how == "avg" else m
    base = 10. ** np.floor(np.log10(v))
    if how == "avg":
        return max(round(v / base), 1) * base
    c = [q * base for q in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10)]
    ok = [q for q in c if (d > q).mean() >= .5]
    return ok[-1] if ok else base


def edges(x, how="grid", k=0, seed=1, lo=None, hi=None):
    """Limits of the intervals. k = 0: a number suited to the sample."""
    x = np.asarray(x, float)
    n = len(x)
    if np.ptp(x) <= 0:
        raise ModelError("The series does not vary.")
    a, b = _pad(x.min(), x.max(), k) if lo is None else (lo, hi)
    K = k or int(np.clip(round(1.5 * n ** .4), 5, 25))
    if how in ("avg", "dist"):
        l = huarng(x, how)
        K = int(np.clip(np.ceil((b - a) / l), 3, max(10, min(60, n // 2)))) if not k else k
        return np.linspace(a, b, K + 1)
    if how == "grid":
        return np.linspace(a, b, K + 1)
    if how == "ratio":
        if x.min() <= 0:
            raise ModelError("Ratio-based intervals need positive values.")
        a = max(a, x.min() * .97)
        return np.geomspace(a, b, K + 1)
    if how == "freq":
        e = np.quantile(x, np.linspace(0, 1, K + 1))
    elif how == "dense":                                                       # Chen and Hsu: the busiest intervals get four, three and two parts
        g = np.linspace(a, b, max(K // 2, 4) + 1)
        c = np.histogram(x, g)[0]
        o = np.argsort(-c, kind="stable")
        P = {o[0]: 4, o[1]: 3, o[2]: 2}
        e = np.concatenate([np.linspace(g[i], g[i + 1], P.get(i, 1) + 1)[:-1] for i in range(len(c)) if c[i] or i in (0, len(c) - 1)] + [[b]])
    elif how == "ent":
        from sklearn.tree import DecisionTreeRegressor                         # splits that tell most about the next value
        t = DecisionTreeRegressor(max_leaf_nodes=K, min_samples_leaf=max(2, n // (4 * K))).fit(x[:-1, None], x[1:])
        e = np.r_[a, np.sort(t.tree_.threshold[t.tree_.feature >= 0]), b]
    else:
        u = len(np.unique(x))
        K = min(K, max(3, u - 1))
        if how == "km":
            from sklearn.cluster import KMeans
            C = KMeans(K, n_init=3, random_state=seed).fit(x[:, None]).cluster_centers_[:, 0]
        elif how == "fcm":
            C = fcm(x, K, seed=seed)[0][:, 0]
        elif how == "gk":
            from sklearn.mixture import GaussianMixture
            C = GaussianMixture(K, random_state=seed, reg_covar=1e-6 * x.var() + 1e-12).fit(x[:, None]).means_[:, 0]
        elif how == "sub":
            C = subtract(x, .5 if not k else 1.6 / K)
        else:                                                                  # self-organising map on a line
            r = np.random.default_rng(seed)
            C = np.quantile(x, (np.arange(K) + .5) / K)
            for q in range(30 * n if n < 400 else 12000):
                v = x[r.integers(n)]
                f = 1 - q / (30 * n if n < 400 else 12000)
                C += .3 * f * np.exp(-(np.arange(K) - np.argmin(np.abs(C - v))) ** 2 / (2 * (max(K / 6, 1) * f + .1) ** 2)) * (v - C)
        C = np.sort(C)
        C = C[np.r_[True, np.diff(C) > 1e-6 * np.ptp(x)]]
        if len(C) < 2:
            return np.linspace(a, b, 4)
        e = np.r_[a, (C[1:] + C[:-1]) / 2, b]
    e = np.unique(e)
    e[0], e[-1] = min(e[0], a), max(e[-1], b)
    e = e[np.r_[True, np.diff(e) > 1e-9 * np.ptp(x)]]
    return e if len(e) > 3 else np.linspace(a, b, 4)


class Sets:
    """Fuzzy sets over the intervals."""

    def __init__(self, e, mf="tri"):
        self.e, self.mf, self.c, self.k = np.asarray(e, float), mf, (e[1:] + e[:-1]) / 2, len(e) - 1
        self.w = np.diff(e)
        self.names = [f"A{i + 1}" for i in range(self.k)]

    def lab(self, v):
        return np.clip(np.searchsorted(self.e, v, side="right") - 1, 0, self.k - 1)

    def mu(self, v, shift=0., wide=1.):
        v = np.clip(np.atleast_1d(np.asarray(v, float)), self.e[0], self.e[-1])[:, None]
        c, k = self.c + shift, self.k
        l = np.r_[c[0] - self.w[0], c[:-1]]
        r = np.r_[c[1:], c[-1] + self.w[-1]]
        l, r = c - (c - l) * wide, c + (r - c) * wide
        if self.mf == "gauss":
            M = np.exp(-.5 * ((v - c) / np.where(v < c, (c - l) / 2.3548 * 1., (r - c) / 2.3548)) ** 2)
        elif self.mf == "bell":
            M = 1 / (1 + np.abs((v - c) / np.where(v < c, (c - l) / 2, (r - c) / 2)) ** 4)
        else:
            t = np.where(v <= c, (v - l) / (c - l), (r - v) / (r - c))
            M = np.clip(t * (1.6 if self.mf == "trap" else 1), 0, 1)
        M = np.where((np.arange(k) == 0) & (v <= c), 1, np.where((np.arange(k) == k - 1) & (v >= c), 1, M))
        return M


# ==================================================================== what is modelled
class Work:
    """The series that the sets describe, and the way back to the level."""

    def __init__(self, y, how, s):
        n = len(y)
        if how == "auto":
            sea = s > 1 and n > 4 * s and nsdiffs(y, s)[0]
            how = "sdif" if sea else ("pct" if (y > 0).all() and _grows(y) else "dif") if ndiffs(y)[0] else "lev"
        if how == "pct" and (y <= 0).any():
            how = "dif"
        if how == "sdif" and (s < 2 or n < 3 * s):
            how = "dif"
        self.how, self.s, self.y = how, s, y
        self.off = {"lev": 0, "dif": 1, "pct": 1, "sdif": s}[how]
        self.z = y if how == "lev" else np.diff(y) if how == "dif" else 100 * (y[1:] / y[:-1] - 1) if how == "pct" else y[s:] - y[:-s]

    def fit(self, f):
        """Fitted values of z (same length, nan at the start) to the level."""
        y, o = self.y, self.off
        g = f if o == 0 else y[:-1] + f if self.how == "dif" else y[:-1] * (1 + f / 100) if self.how == "pct" else y[:-o] + f
        return np.r_[np.full(o, np.nan), g]

    def back(self, P):
        """Paths of z (N x H) to paths of the level."""
        y = self.y
        if self.how == "lev":
            return P
        if self.how == "dif":
            return y[-1] + np.cumsum(P, 1)
        if self.how == "pct":
            return y[-1] * np.cumprod(1 + np.maximum(P, -95) / 100, 1)
        s, H = self.s, P.shape[1]
        o = np.empty_like(P)
        for h in range(H):
            o[:, h] = P[:, h] + (y[len(y) + h - s] if h < s else o[:, h - s])
        return o


def _grows(y):
    """Changes grow with the level."""
    k = len(y) // 2
    d = np.abs(np.diff(y))
    return y[k:].mean() > 1.3 * y[:k].mean() and d[k:].mean() > 1.3 * d[:k].mean()


WN = {"lev": "level", "dif": "changes", "pct": "percentage changes", "sdif": "seasonal changes"}

# ==================================================================== common options
KO = I("k", "Fuzzy sets", 0, 0, 60, "0: a number suited to the sample")
KA = S("ksel", "Number of sets", {"rule": "By a rule, or as typed below", "cv": "The best on the last fifth of the sample"}, quick="rule")


def opts(part="grid", mf=True, var="auto", ksel=True):
    P = {k: PART[k] for k in [part] + [q for q in PART if q != part]}
    V = {k: VAR[k] for k in [var] + [q for q in VAR if q != var]}
    return [S("var", "What the sets describe", V, help="Rules between levels cannot leave the range of the past. Changes solve this for a series with a trend."), S("part", "Intervals", P)] + ([KA] if ksel else []) + [KO] + ([S("mf", "Shape of the sets", MF)] if mf else [])


SIMO = [I("sim", "Simulated futures", 1000, 200, 10000, quick=300, deep=4000, step=100)]
def AD(auto=False):
    return [F("adapt", "Adaptive expectation: share of the rule, %", 100., 0., 100., "Level: ŷ = y + h (rule − y). Changes: ŷ = mean + h (rule − mean). 100: only the rule.", step=5.), B("adauto", "Find this share from the data", auto, "Calms rules that overreact.")]


class Model:
    """Interface: learn(z) then point(hist) for many histories at once (N x m, newest first)."""
    m, own = 1, None

    def __init__(self, st, o):
        self.S, self.o = st, o


def run(y, H, d, o, build, name, ks=None):
    """Learns, simulates and explains. build(sets, options, work) -> Model."""
    w = Work(y, o.get("var", "lev"), d.s)
    z = w.z
    if len(z) < 14:
        raise ModelError("Fuzzy time series need at least 15 periods.")
    how, T = o.get("part", "grid"), None
    k = o.get("k", 0)

    def make(zz, k):
        S_ = Sets(edges(zz, how, k, d.seed), o.get("mf", "tri"))
        M = build(S_, o, w)
        M.learn(zz)
        return M
    if o.get("ksel") == "cv" and d.state and "k" in d.state:
        k = d.state["k"]
    elif o.get("ksel") == "cv":
        c = max(12, len(z) * 4 // 5)
        T = []
        for q in (ks or [3, 4, 5, 6, 7, 9, 11, 14, 17, 21, 26]):
            if q > c // 2:
                continue
            try:
                M = make(z[:c], q)
                f = one(M, z)
                e = z[c:] - f[c:]
                T.append((q, M.S.k, np.sqrt(np.mean(e ** 2)), np.sqrt(np.nanmean((z[:c] - f[:c]) ** 2))))
            except (ModelError, ValueError, np.linalg.LinAlgError):
                continue
        if T:
            k = min(T, key=lambda t: t[2])[0]
    M = make(z, k)
    f = one(M, z)
    h = o.get("adapt", 100.) / 100
    lev, mz = w.how == "lev", z.mean()
    if o.get("adauto"):                                                        # slope of what came on what the rules said
        g = np.isfinite(f[1:])
        q = z[:-1][g] if lev else mz
        a, b_ = f[1:][g] - q, z[1:][g] - q
        h = float(np.clip(a @ b_ / max(a @ a, 1e-300), 0, 1))
    if h < 1:
        q = np.r_[np.nan, z[:-1]] if lev else mz
        f = q + h * (f - q)
    e = (z - f)[np.isfinite(f)]
    e0 = e - e.mean()
    r, N = d.rng(), int(o.get("sim", 1000))
    m = M.m
    Lg = np.repeat(z[::-1][:m][None], N, 0)
    P = np.empty((N, H))
    cap = 3 * np.ptp(z)
    U = np.empty(H)
    Lu = z[::-1][:m][None].copy()
    for q in range(H):
        a = M.point(Lg, len(z) + q)
        a = (q0 := Lg[:, 0] if lev else mz) + h * (a - q0) if h < 1 else a
        v = M.draw(Lg, len(z) + q, r) if M.own else a + r.choice(e0, N)
        v = np.clip(v, z.min() - cap, z.max() + cap)
        P[:, q] = v
        Lg = np.column_stack([v, Lg[:, :-1]]) if m > 1 else v[:, None]
        u = M.point(Lu, len(z) + q)
        u = (q0 := Lu[:, 0] if lev else mz) + h * (u - q0) if h < 1 else u
        U[q] = u[0]
        Lu = np.column_stack([u, Lu[:, :-1]]) if m > 1 else u[:, None]
    P = w.back(P)
    fit = w.fit(f)
    pt = show(M, w, y, f, T, h, U, H) if d.show else []
    return Fc(P.mean(0), paths=P, fit=fit, k=min(M.S.k, len(z) // 3), label=f"{M.S.k} sets on the {WN[w.how]}" + (f", {M.say}" if getattr(M, "say", "") else ""), parts=pt, state={"k": k})


def one(M, z):
    """One-step values for every period."""
    m, n = M.m, len(z)
    Lg = np.column_stack([z[m - 1 - i:n - 1 - i] for i in range(m)])
    t = np.arange(m, n)
    return np.r_[np.full(m, np.nan), M.point(Lg, t)]


def show(M, w, y, f, T, h, U, H):
    """Tables and figures shared by all fuzzy time series."""
    S_, z = M.S, w.z
    lab = S_.lab(z)
    pt = []
    cnt = np.bincount(lab, minlength=S_.k)
    pt.append(("table", pd.DataFrame({"Set": S_.names, "From": S_.e[:-1], "To": S_.e[1:], "Middle": S_.c, "Length": S_.w, "Periods": cnt}), "Intervals and fuzzy sets", f"The sets describe the {WN[w.how]}. {int((cnt == 0).sum())} of {S_.k} sets were never visited."))
    g = np.linspace(S_.e[0], S_.e[-1], 400)
    G = S_.mu(g)
    pt.append(("curves", g, {S_.names[i]: G[:, i] for i in range(S_.k)}, "Membership functions", "Membership", WN[w.how].capitalize()))
    if S_.k <= 40:
        R = np.zeros((S_.k, S_.k))
        np.add.at(R, (lab[:-1], lab[1:]), 1)
        Rp = R / np.maximum(R.sum(1, keepdims=True), 1)
        pt.append(("heat", Rp, S_.names, S_.names, "From one set to the next", "Share of the moves from the set in the row to the set in the column. A strong diagonal: the series stays where it is.", "Next period"))
        rl = []
        for i in range(S_.k):
            j = np.flatnonzero(R[i])
            if len(j):
                rl.append({"Rule": f"{S_.names[i]} → " + ", ".join(S_.names[q] for q in j), "Times used": int(R[i].sum()), "Certainty": float(Rp[i].max()), "Mean of the middles": float(Rp[i] @ S_.c)})
        if rl:
            pt.append(("table", pd.DataFrame(rl), "First-order relations between the sets", "Certainty: share of the most frequent consequence."))
        c1 = float(np.mean([(Rp[i].max()) for i in lab[:-1]]))
        pt.append(("tests", _tests(lab, S_.k), "Do the sets carry memory?", f"On average the most frequent consequence came in {100 * c1:.0f}% of the cases."))
    if T:
        D = pd.DataFrame(T, columns=["Tried", "Sets", "Error, last fifth", "Error, before"])
        pt.append(("table", D, "Number of sets", "One-step errors on the scale of the sets. Many sets fit the past better and forecast worse."))
        pt.append(("curves", D["Sets"].to_numpy(float), {"Last fifth": D["Error, last fifth"].to_numpy(), "Before": D["Error, before"].to_numpy()}, "Error by number of sets", "RMSE", "Fuzzy sets"))
    if h < 1:
        pt.append(("table", pd.DataFrame({"Share of the rule, %": [100 * h], ("Share of the last value, %" if w.how == "lev" else "Share of the mean change, %"): [100 - 100 * h]}), "Adaptive expectation", "The forecast moves only this share of the way to the value of the rule."))
    pt.append(("lines", {("Level" if w.how == "lev" else WN[w.how].capitalize()): z, "Middle of the set": S_.c[lab], "Value of the rules, one step": f}, "The series, its fuzzy version and the rules"))
    rows = []
    for t in range(len(z) - 1, max(len(z) - 13, M.m - 1), -1):
        rows.append({"Periods before the end": len(z) - 1 - t, "Value": z[t], "Set": S_.names[lab[t]], "Membership": float(S_.mu(z[t:t + 1])[0].max()), "Set before": S_.names[lab[t - 1]], "Value of the rules": f[t], "Error": z[t] - f[t]})
    pt.append(("table", pd.DataFrame(rows), "The last twelve periods in fuzzy terms"))
    pt.append(("table", pd.DataFrame({"Periods ahead": range(1, H + 1), "Value of the rules": U, "Set": [S_.names[i] for i in S_.lab(U)]}), "Path of the rules after the sample", "Fed with their own forecasts and without shocks. The forecast itself is the mean of simulated futures."))
    return tidy(pt + (M.parts(z, w) or []))


def tidy(pt):
    """("heat", matrix, columns, rows, title, note, title of the columns) to the form that the page draws."""
    return [("heat", q[1], q[2], q[3], q[4], "Share", q[5] if len(q) > 5 else "", q[6] if len(q) > 6 else "") if q and q[0] == "heat" else q for q in pt]


def _tests(l, k):
    """Independence of consecutive sets, first against second order, first half against second half."""
    n = len(l)
    N = np.zeros((k, k))
    np.add.at(N, (l[:-1], l[1:]), 1)
    out = []

    def lr(N):
        N = N[N.sum(1) > 0][:, N.sum(0) > 0]
        E = N.sum(1, keepdims=True) * N.sum(0, keepdims=True) / N.sum()
        g = N > 0
        return 2 * (N[g] * np.log(N[g] / E[g])).sum(), max((N.shape[0] - 1) * (N.shape[1] - 1), 1)
    r = np.random.default_rng(1)
    g, df = lr(N)
    b = []
    for _ in range(199):
        q = r.permutation(l)
        M = np.zeros((k, k))
        np.add.at(M, (q[:-1], q[1:]), 1)
        b.append(lr(M)[0])
    out.append(("Independence of consecutive sets", "The next set does not depend on the present one", g, "Permutations, 199", (1 + np.sum(np.array(b) >= g)) / 200, "The relations carry information", "The rules are no better than chance"))
    if n > 30:                                                                 # second order, by simulation from the first-order chain
        P = N / np.maximum(N.sum(1, keepdims=True), 1)

        def g2(l):
            t = 0.
            for i in range(k):
                w = np.flatnonzero(l[1:-1] == i)
                if len(w) > 3:
                    M = np.zeros((k, k))
                    np.add.at(M, (l[w], l[w + 2]), 1)
                    if (M.sum(1) > 0).sum() > 1 and (M.sum(0) > 0).sum() > 1:
                        t += lr(M)[0]
            return t
        v = g2(l)
        cs = np.cumsum(P, 1)
        b = []
        for _ in range(99):
            q = np.empty(n, int)
            q[0] = l[0]
            u = r.random(n)
            for t in range(1, n):
                q[t] = min(np.searchsorted(cs[q[t - 1]], u[t]), k - 1) if cs[q[t - 1], -1] > .5 else l[r.integers(n)]
            b.append(g2(q))
        out.append(("First order against second order", "One past period is enough", v, "Simulated chains, 99", (1 + np.sum(np.array(b) >= v)) / 100, "Use a higher order", "First order is enough"))
        h = n // 2
        A = [np.zeros((k, k)), np.zeros((k, k))]
        np.add.at(A[0], (l[:h - 1], l[1:h]), 1)
        np.add.at(A[1], (l[h:-1], l[h + 1:]), 1)

        def st(A):
            t = 0.
            for i in range(k):
                M = np.array([A[0][i], A[1][i]])
                if (M.sum(1) > 0).all() and (M.sum(0) > 0).sum() > 1:
                    t += lr(M)[0]
            return t
        v = st(A)
        b = []
        for _ in range(199):
            q = r.random(n - 1) < h / n
            C = [np.zeros((k, k)), np.zeros((k, k))]
            np.add.at(C[0], (l[:-1][q], l[1:][q]), 1)
            np.add.at(C[1], (l[:-1][~q], l[1:][~q]), 1)
            b.append(st(C))
        out.append(("Same relations in both halves", "The relations do not change over time", v, "Permutations, 199", (1 + np.sum(np.array(b) >= v)) / 200, "They change: use a time-variant or nonstationary model", "No change shown"))
    return out


# ==================================================================== first order, any weights
class Groups(Model):
    """Fuzzy logical relationship groups. rule(i, seq) -> weights of the consequences, in the order of time."""

    def __init__(self, st, o, kind):
        super().__init__(st, o)
        self.kind = kind

    def learn(self, z):
        S_, o = self.S, self.o
        l = S_.lab(z)
        k = S_.k
        self.W = np.zeros((k, k))
        self.seq = [[] for _ in range(k)]
        for a, b in zip(l[:-1], l[1:]):
            self.seq[a].append(b)
        for i in range(k):
            q = np.array(self.seq[i], int)
            if not len(q):
                self.W[i, i] = 1                                               # an empty group: stay
                continue
            if self.kind == "chen":
                self.W[i, np.unique(q)] = 1
            elif self.kind == "yu":                                            # later cases weigh more
                np.add.at(self.W[i], q, np.arange(1, len(q) + 1))
            elif self.kind == "freq":
                np.add.at(self.W[i], q, 1)
            elif self.kind == "exp":
                np.add.at(self.W[i], q, o["c"] ** (np.arange(len(q)) - len(q) + 1.))
            elif self.kind == "trend":                                         # Cheng: runs of up, down and no change
                n = {-1: 0, 0: 0, 1: 0}
                for b in q:
                    s = int(np.sign(b - i))
                    n[s] += 1
                    self.W[i, b] += n[s]
        self.W /= self.W.sum(1, keepdims=True)
        self.T = self.W @ S_.c

    def point(self, Lg, t):
        v = Lg[:, 0]
        if self.o.get("fire") == "soft":
            M = self.S.mu(v)
            return M @ self.T / M.sum(1)
        return self.T[self.S.lab(v)]

    def parts(self, z, w):
        S_ = self.S
        r = [{"If the present set is": S_.names[i], "then": ", ".join(f"{S_.names[j]} ({self.W[i, j]:.2f})" for j in np.flatnonzero(self.W[i] > 1e-9)), "Value": self.T[i], "Cases": len(self.seq[i])} for i in range(S_.k)]
        x = np.linspace(S_.e[0], S_.e[-1], 300)
        return [("table", pd.DataFrame(r), "Rules and weights", "Sets without cases keep their own middle."), ("curves", x, {"Rules": self.point(x[:, None], 0), "No change": x}, "What the rules say for each present value", "Next value", "Present value")]


FIRE = S("fire", "Which rules answer", {"hard": "Only the rule of the strongest set", "soft": "All rules, by membership"})
ST = ["Divide the range into intervals and define a fuzzy set on each.", "Replace each value by the set to which it belongs most.", "Collect the relations: from this set to that set.", "Turn the consequences into a number with the middles of the intervals.", "Repeat with the own forecast for later periods, and simulate futures with drawn errors."]


def fts(key, name, extra, ref, pk, desc, when, eq="", part="grid", x=0, sens=("k", [0, 5, 9, 15]), slow=0, minn=15, can=None, steps=None, ksel=True, mf=True, tags="", ad=True, var="auto"):
    O = opts(part, mf, var, ksel) + list(extra) + (AD(ad == "auto") if ad else []) + SIMO
    return method(key, name, "fuz", O, ref, pk, desc, when, steps or ST, eq, dict(nonlin=1) | (can or {}), x, minn, slow, sens, False, tags)


@fts("ftchen", "Chen: groups of fuzzy relations", [FIRE], "Chen (1996); Song and Chissom (1993)", "pyFTS, AnalyzeTS", "The classic of fuzzy time series: all consequences of a set weigh the same", "Short series and rough data. The usual benchmark of the fuzzy family.", "A_i → A_{j1}, A_{j2}, …;  ŷ = mean of the middles m_{j}")
def f_chen(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Groups(s, o, "chen"), "Chen")


@fts("ftyu", "Yu: later relations weigh more", [FIRE], "Yu (2005)", "pyFTS", "Repeated consequences are kept and recent ones weigh more", "Relations that shift slowly.", "w_q = q / Σq, in the order of time")
def f_yu(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Groups(s, o, "yu"), "Yu")


@fts("ftcheng", "Cheng: trend-weighted relations", [FIRE], "Cheng, Chen and Wu (2009); Cheng, Chen, Teoh and Chiang (2008)", "pyFTS", "Rises, falls and stays are counted apart; the longer a direction lasts, the more it weighs", "Series that move in one direction for a while.", "w = count of the same direction so far")
def f_cheng(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Groups(s, o, "trend"), "Cheng")


@fts("ftefendi", "Efendi and Ismail: weights by frequency", [FIRE], "Efendi, Ismail and Deris (2013)", "pyFTS", "Each consequence weighs as often as it came", "Enough cases for each set.", "w_ij = n_ij / n_i")
def f_efendi(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Groups(s, o, "freq"), "Efendi")


@fts("ftsadaei", "Sadaei: exponential weights", [F("c", "Base of the weights", 1.1, 1.0, 5., "1: all cases weigh the same.", step=.05), FIRE], "Sadaei, Enayatifar, Abdullah and Gani (2014)", "pyFTS", "The weight of a case falls with its age at a fixed rate", "Relations that change; the base sets the speed of forgetting.", "w_q ∝ c^q", sens=("c", [1., 1.1, 1.5, 2.]))
def f_sadaei(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Groups(s, o, "exp"), "Sadaei")


# ==================================================================== relation matrices
class SongC(Model):
    """Song and Chissom: union of the relations, max-min composition; time-invariant or on a window."""

    def learn(self, z):
        S_ = self.S
        self.w = 0 if self.o["win"] == 0 else max(2, min(self.o["win"], len(z) // 2))
        self.z = z
        self.m = max(self.w + 1, 1) if self.w else 1
        if not self.w:
            self.R = self.rel(self.three(z))

    def three(self, z):
        """Memberships 1, 0.5, 0 of the first papers, or the chosen functions."""
        l = self.S.lab(z)
        if self.o["mem"] == "cl":
            M = np.zeros((len(l), self.S.k))
            i = np.arange(len(l))
            for q in (-1, 1):
                j = l + q
                g = (j >= 0) & (j < self.S.k)
                M[i[g], j[g]] = .5
            M[i, l] = 1
            return M
        return self.S.mu(z)

    @staticmethod
    def rel(M):
        return np.max(np.minimum(M[:-1, :, None], M[1:, None, :]), 0)

    def comp(self, a, R):
        return np.max(np.minimum(a[:, :, None], R), 1) if self.o["op"] == "mm" else np.max(a[:, :, None] * R, 1)

    def defuzz(self, F):
        """One largest: its middle. Neighbours that are equally large: middle of them. Otherwise the centre of gravity."""
        F = np.where(F.max(1, keepdims=True) <= 0, 1, F)
        if self.o["df"] == "cog":
            return F @ self.S.c / F.sum(1)
        T = F >= F.max(1, keepdims=True) - 1e-12
        o = T @ self.S.c / T.sum(1)
        return o

    def point(self, Lg, t):
        a = self.three(Lg[:, 0])
        if not self.w:
            return self.defuzz(self.comp(a, self.R[None]))
        N, m = Lg.shape
        A = self.three(Lg.ravel()).reshape(N, m, -1)[:, ::-1]                   # oldest first
        out = np.empty(N)
        for i in range(0, N, 400):
            B_ = A[i:i + 400]
            R = np.max(np.minimum(B_[:, :-1, :, None], B_[:, 1:, None, :]), 1)
            out[i:i + 400] = self.defuzz(self.comp(a[i:i + 400], R))
        return out

    def parts(self, z, w):
        if self.w:
            self.R = self.rel(self.three(z[-self.m:]))
        return [("heat", self.R, self.S.names, self.S.names, "Fuzzy relation R" + (f", last {self.w} periods" if self.w else ""), "Degree to which the set in the row leads to the set in the column.", "Next period")]


@fts("ftsong", "Song and Chissom: fuzzy relation", [I("win", "Window of the relation", 0, 0, 200, "0: time-invariant, the whole sample. 2 or more: time-variant."), S("mem", "Memberships", {"cl": "1, 0.5 and 0 (first papers)", "mf": "From the shape of the sets"}), S("op", "Composition", {"mm": "Max-min", "mp": "Max-product"}), S("df", "Back to a number", {"max": "Middle of the largest memberships", "cog": "Centre of gravity"})],
     "Song and Chissom (1993, 1994)", "pyFTS", "The first fuzzy time series: one relation matrix joins all sets", "To follow the first papers; time-invariant and time-variant versions.", "F(t) = F(t−1) ∘ R,  R = ∪ (F(t−2)ᵀ × F(t−1))", sens=("win", [0, 3, 6, 12]))
def f_song(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: SongC(s, o), "Song and Chissom")



class Mark(Model):
    """Markov chains on the sets: Sullivan and Woodall; Tsaur with the own value and adjustments."""

    def learn(self, z):
        l, k = self.S.lab(z), self.S.k
        N = np.zeros((k, k))
        np.add.at(N, (l[:-1], l[1:]), 1)
        N += self.o["add"] * (np.abs(np.subtract.outer(np.arange(k), np.arange(k))) <= 1)
        N[N.sum(1) == 0] = np.eye(k)[N.sum(1) == 0]
        self.P = N / N.sum(1, keepdims=True)
        self.m = 2

    def point(self, Lg, t):
        S_, y = self.S, Lg[:, 0]
        i = S_.lab(y)
        if self.o["kind"] == "sw":
            M = S_.mu(y)
            M /= M.sum(1, keepdims=True)
            return M @ self.P @ S_.c
        P = self.P[i]
        f = P @ S_.c + P[np.arange(len(i)), i] * (y - S_.c[i])                 # the own value in place of the middle
        if self.o["adj"]:
            j = S_.lab(Lg[:, 1])
            f = f + np.where(P[np.arange(len(i)), i] > 0, (i - j) * S_.w.mean() / 2 * (1 - P[np.arange(len(i)), i]), 0)
        return f

    def parts(self, z, w):
        P, k = self.P, self.S.k
        A = np.vstack([P.T - np.eye(k), np.ones(k)])
        s = np.linalg.lstsq(A, np.r_[np.zeros(k), 1], rcond=None)[0]
        s = np.maximum(s, 0) / np.maximum(s, 0).sum()
        with np.errstate(all="ignore"):
            T = pd.DataFrame({"Set": self.S.names, "Share in the sample": np.bincount(self.S.lab(z), minlength=k) / len(z), "Share in the long run": s, "Mean stay, periods": 1 / (1 - np.diag(P)), "Periods until it comes back": np.where(s > 1e-9, 1 / s, np.nan)})
        ev = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
        return [("heat", P, self.S.names, self.S.names, "Transition probabilities", "", "Next period"), ("table", T, "The chain in the long run", f"Second largest root {ev[1] if k > 1 else 0:.3f}: the closer to 1, the longer the past matters.")]


@fts("fttsaur", "Fuzzy Markov chain", [S("kind", "Version", {"ts": "Tsaur: own value and adjustments", "sw": "Sullivan and Woodall: probabilities of the sets"}), B("adj", "Adjust for the last jump (Tsaur)", True), F("add", "Pseudo-cases for neighbours", 0., 0., 5., "Lets the chain move to sets next to the present one even if this never happened.", step=.1)],
     "Tsaur (2012); Sullivan and Woodall (1994)", "pyFTS", "Moves between the sets follow a Markov chain", "Exchange rates and other series without strong trend.", "ŷ = Σ_j p_ij m_j, with y_t in place of m_i", sens=("kind", ["ts", "sw"]))
def f_tsaur(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Mark(s, o), "Markov")


class Hwang(Model):
    """Changes in a window: Hwang, Chen and Lee (1998); Abbasov and Mamedova (2003)."""

    def learn(self, z):
        self.w = max(2, min(self.o["win"], len(z) // 2))
        self.m = self.w
        self.C = self.o["C"] or 0.
        if self.o["kind"] == "am" and not self.C:                              # the constant with the best fit
            self.C, b = 1., np.inf
            for c in 2. ** np.arange(-8, 9) / self.S.w.mean():
                self.C = c
                f = one(self, z)
                e = np.nanmean((z - f) ** 2)
                if e < b:
                    b, best = e, c
            self.C = best

    def mem(self, v):
        if self.o["kind"] == "am":
            return 1 / (1 + (self.C * (v[..., None] - self.S.c)) ** 2)
        return self.S.mu(v.ravel()).reshape(*v.shape, -1)

    def point(self, Lg, t):
        M = self.mem(Lg)                                                       # N x window x sets, newest first
        R = np.minimum(M[:, 1:], M[:, :1]) if self.o["op"] == "min" else M[:, 1:] * M[:, :1]
        F_ = R.max(1)
        q = F_.sum(1)
        return np.where(q > 1e-12, F_ @ self.S.c / np.where(q > 1e-12, q, 1), Lg[:, 0])

    def parts(self, z, w):
        M = self.mem(z[::-1][:self.w][None])[0]
        return [("heat", M, self.S.names, ["Present"] + [f"{i} before" for i in range(1, self.w)], "Memberships in the window", f"The present change is compared with those before it." + (f" Constant C = {self.C:.4g}." if self.o["kind"] == "am" else ""), "Set")]


@fts("fthwang", "Changes in a window: Hwang, Chen and Lee; Abbasov and Mamedova", [S("kind", "Version", {"am": "Abbasov and Mamedova", "hcl": "Hwang, Chen and Lee"}), I("win", "Window", 7, 2, 60), F("C", "Constant C (Abbasov and Mamedova)", 0., 0., 1e6, "0: the value with the best fit"), S("op", "Joint membership", {"min": "Minimum", "prod": "Product"})],
     "Hwang, Chen and Lee (1998); Abbasov and Mamedova (2003)", "pyFTS, AnalyzeTS", "The next change is like the present one, as far as the window supports it", "Population and other smooth series described by their changes.", "F(t) = max_w (O^w(t) ∧ K(t))", sens=("win", [3, 5, 7, 12]), ad="auto")
def f_hwang(y, H, d, o):
    if o["var"] == "auto" and Work(y, "auto", d.s).how == "lev":               # the method describes changes
        o = o | {"var": "dif"}
    return run(y, H, d, o, lambda s, o, w: Hwang(s, o), "Window")


class Comp(Model):
    """Value inside the consequence from the last differences: Singh; Chen and Hsu; Huarng's heuristic."""

    def __init__(self, st, o, kind):
        super().__init__(st, o)
        self.kind, self.m = kind, 3

    def learn(self, z):
        k = self.S.k
        l = self.S.lab(z)
        N = np.zeros((k, k))
        np.add.at(N, (l[:-1], l[1:]), 1)
        N[N.sum(1) == 0] = np.eye(k)[N.sum(1) == 0]
        self.N = (N > 0).astype(float) if self.o["wt"] == "eq" else N
        self.V = None

    def point(self, Lg, t):
        S_ = self.S
        E, E1, E2 = Lg.T[:3]
        i = S_.lab(E)
        W = self.N[i].copy()
        lo, hi, c = S_.e[:-1], S_.e[1:], S_.c
        if self.kind == "singh":
            D = np.abs(np.abs(E - E1) - np.abs(E1 - E2))
            X = np.stack([E + a * D for a in (.5, -.5, 1, -1, .25, -.25, 2, -2, 1 / 6, -1 / 6, 3, -3)], 1)
            I_ = (X[:, :, None] >= lo) & (X[:, :, None] <= hi)
            V = ((X[:, :, None] * I_).sum(1) + c) / (I_.sum(1) + 1)
        elif self.kind == "ch":
            d = np.abs((E - E1) - (E1 - E2))
            inn = lambda v: (v[:, None] >= lo) & (v[:, None] <= hi)
            up, dn = inn(E + 2 * d) | inn(E - 2 * d), inn(E + d / 2) | inn(E - d / 2)
            V = np.where(up, lo + .75 * S_.w, np.where(dn, lo + .25 * S_.w, c))
        else:                                                                  # Huarng: only consequences in the direction of the last change
            s = np.sign(E - E1)[:, None]
            j = np.arange(S_.k)[None]
            G = W * np.where(s > 0, j >= i[:, None], np.where(s < 0, j <= i[:, None], True))
            z = G.sum(1) == 0
            G[z] = np.eye(S_.k)[i[z]]
            W, V = G, np.repeat(c[None], len(E), 0)
        return (W * V).sum(1) / W.sum(1)

    def parts(self, z, w):
        a = one(self, z)
        g = Groups(self.S, {"fire": "hard"}, "chen")
        g.learn(z)
        b = one(g, z)
        q = np.isfinite(a) & np.isfinite(b)
        return [("table", pd.DataFrame({"Rule": ["This method", "Chen (1996) on the same sets"], "One-step RMSE in the sample": [np.sqrt(np.mean((z - a)[q] ** 2)), np.sqrt(np.mean((z - b)[q] ** 2))]}), "What the refinement brings", "On the scale of the sets, inside the sample.")]


WT = S("wt", "Consequences weigh", {"eq": "The same", "fr": "By frequency"})


@fts("ftsingh", "Singh: computational method", [WT], "Singh (2007)", "AnalyzeTS", "The value inside the next interval comes from the last differences of the series", "Sharper values than the middles of the intervals.", "D = ||E_t − E_{t−1}| − |E_{t−1} − E_{t−2}||", sens=("wt", ["eq", "fr"]))
def f_singh(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Comp(s, o, "singh"), "Singh")


@fts("ftchsu", "Chen and Hsu: denser intervals, quarter points", [WT], "Chen and Hsu (2004)", "AnalyzeTS", "Busy intervals are split; the forecast is the quarter, the middle or three quarters of the next interval", "Data that gather in a few places.", "ŷ ∈ {0.25, 0.5, 0.75} point of A_j", part="dense")
def f_chsu(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Comp(s, o, "ch"), "Chen and Hsu")


@fts("fthuarng", "Huarng: heuristic direction", [WT], "Huarng (2001a, 2001b)", "pyFTS", "Only consequences in the direction of the last change count; the length of the intervals comes from the data", "Series whose changes keep their direction.", "h_t = sign(y_t − y_{t−1})", part="dist", ad="auto")
def f_huarng(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Comp(s, o, "hu"), "Huarng")


# ==================================================================== high order, season, other series
class High(Model):
    """Patterns of several sets; a pattern never seen falls back to a shorter one."""

    def learn(self, z):
        o, S_ = self.o, self.S
        P = int(o["p"])
        l = S_.lab(z)
        n = len(l)
        self.sel = None
        if not P:
            c, T = max(12, n * 3 // 4), []
            for p in range(1, min(6, n // 6) + 1):
                self.p, self.m = p, p
                self.table(l[:c], z[:c])
                f = self.point(np.column_stack([z[p - 1 - i:n - 1 - i] for i in range(p)]), np.arange(p, n))
                T.append((p, np.sqrt(np.mean((z[p:] - f)[c - p:] ** 2)), len(self.D[p]), 100 * np.mean([self.hit(l, t, p) for t in range(c, n)])))
            self.sel = T
            P = min(T, key=lambda t: t[1])[0]
        self.p = self.m = P
        self.table(l, z)
        self.say = f"order {P}"

    def table(self, l, z):
        self.D = {}
        a = self.o["wt"]
        for p in range(1, self.p + 1):
            D = {}
            for t in range(p, len(l)):
                D.setdefault(tuple(l[t - p:t][::-1]), []).append(t)
            Q = {}
            for k, v in D.items():
                w = np.ones(len(v)) if a == "fr" else np.arange(1., len(v) + 1) if a == "yu" else None
                Q[k] = float(np.mean(self.S.c[np.unique(l[v])]) if w is None else w @ self.S.c[l[v]] / w.sum())
            self.D[p] = Q

    def hit(self, l, t, p):
        return tuple(l[t - p:t][::-1]) in self.D[p]

    def point(self, Lg, t):
        A = self.S.lab(Lg[:, :self.p])
        U, inv = np.unique(A, axis=0, return_inverse=True)
        v = np.empty(len(U))
        for j, u in enumerate(U):
            u = tuple(int(q) for q in u)
            for p in range(self.p, 0, -1):
                if u[:p] in self.D[p]:
                    v[j] = self.D[p][u[:p]]
                    break
            else:
                v[j] = self.S.c[u[0]]
        return v[np.ravel(inv)]

    def parts(self, z, w):
        pt = []
        if self.sel:
            pt.append(("table", pd.DataFrame(self.sel, columns=["Order", "Error, last quarter", "Patterns", "Seen before, %"]), "Choice of the order", "With a high order most patterns are new, and the rules cannot answer."))
        l, N = self.S.lab(z), self.S.names
        c = {}
        for t in range(self.p, len(l)):
            c.setdefault(tuple(l[t - self.p:t]), []).append(l[t])
        q = sorted(c.items(), key=lambda v: -len(v[1]))[:30]
        pt.append(("table", pd.DataFrame([{"Pattern, oldest first": " → ".join(N[i] for i in k), "Consequences": ", ".join(f"{N[i]} ({v.count(i)})" for i in sorted(set(v))), "Cases": len(v), "Value": self.D[self.p][tuple(k[::-1])]} for k, v in q]), "The most frequent patterns", f"{len(c)} patterns in all."))
        return pt


HW = S("wt", "Consequences weigh", {"eq": "The same (Chen)", "fr": "By frequency", "yu": "Later ones more"})


@fts("fthigh", "High-order fuzzy time series", [I("p", "Order", 0, 0, 12, "0: the best on the last quarter of the sample"), HW], "Chen (2002); Chen and Chen (2011)", "pyFTS", "Rules look at several past sets at once", "When the test of the order says that one period is not enough, and the sample is long.", "A_{i1}, A_{i2}, …, A_{ip} → A_j", sens=("p", [1, 2, 3, 4]), ksel=False)
def f_high(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: High(s, o), "High order")


class Seas(Model):
    """Rules by season, alone or with the present set."""

    def __init__(self, st, o, w):
        super().__init__(st, o)
        self.s, self.off = max(w.s, 1), w.off
        if self.s < 2:
            raise ModelError("This method needs a season. Set the season length at the top of the page.")
        self.m = self.s if o["kind"] == "lag" else 1

    def learn(self, z):
        S_, s = self.S, self.s
        n = len(z)
        l = S_.lab(z)
        kd = self.o["kind"]
        self.A, self.G, self.mean = {}, {}, z.mean()
        if kd == "lag":
            for t in range(s, n):
                self.A.setdefault((l[t - s], l[t - 1]), []).append(l[t])
                self.G.setdefault((l[t - s],), []).append(l[t])
        else:
            for t in range(1, n):
                self.A.setdefault((t % s, l[t - 1]), []).append(l[t])
            for t in range(n):
                self.G.setdefault((t % s,), []).append(l[t])
        w = lambda v: float(np.mean(S_.c[v]) if self.o["wt"] == "fr" else np.arange(1, len(v) + 1) @ S_.c[v] / (len(v) * (len(v) + 1) / 2))
        self.VA, self.VG = {k: w(v) for k, v in self.A.items()}, {k: w(v) for k, v in self.G.items()}

    def point(self, Lg, t):
        l = self.S.lab(Lg)
        t = np.broadcast_to(np.asarray(t), len(Lg))
        a = l[:, self.s - 1] if self.o["kind"] == "lag" else t % self.s
        K = np.column_stack([a, l[:, 0]])
        U, inv = np.unique(K, axis=0, return_inverse=True)
        q = np.empty(len(U))
        for j, (u, v) in enumerate(U):
            k = (int(u), int(v))
            g = self.VG.get((k[0],), self.S.c[k[1]] if self.o["kind"] == "lag" else self.mean)
            r = self.VA.get(k)
            m = len(self.A.get(k, ()))
            q[j] = g if self.o["kind"] == "sea" or r is None else (m * r + 2 * g) / (m + 2)
        return q[np.ravel(inv)]

    def parts(self, z, w):
        if self.o["kind"] == "lag":
            return []
        s = self.s
        M = np.zeros((s, self.S.k))
        l = self.S.lab(z)
        np.add.at(M, (np.arange(len(l)) % s, l), 1)
        return [("heat", M / np.maximum(M.sum(1, keepdims=True), 1), self.S.names, [f"Season {(i + self.off) % s + 1}" for i in range(s)], "Sets by season", "Share of the periods of a season in each set. Seasons are counted from the first period of the sample.", "Set"), ("table", pd.DataFrame({"Season": [(i + self.off) % s + 1 for i in range(s)], "Value of the season's rule": [self.VG.get((i,), np.nan) for i in range(s)]}), "Rules of the seasons")]


@fts("ftseas", "Seasonal fuzzy time series", [S("kind", "Rules", {"both": "Season and present set", "sea": "Season alone (Chang)", "lag": "The same season of the last cycle and the present set (Song)"}), S("wt", "Consequences weigh", {"fr": "By frequency", "yu": "Later ones more"})], "Song (1999); Chang (1997)", "pyFTS", "Each season has its own rules", "Monthly or quarterly data with a stable season.", "S_i, A_j → A_k", can=dict(season=1), var="dif", sens=("kind", ["both", "sea", "lag"]), minn=30)
def f_seas(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Seas(s, o, w), "Season")


# ==================================================================== time-variant and nonstationary
class Shift(Model):
    """Groups whose sets move and widen with the last errors: nonstationary fuzzy sets; or groups of a moving window."""

    def __init__(self, st, o, kind):
        super().__init__(st, o)
        self.kind = kind

    def learn(self, z):
        o = self.o
        self.w = max(3, min(o["win"], len(z) // 2 - 2))
        self.g = Groups(self.S, {"fire": "soft", "c": o.get("c", 1.1)}, o["wt"])
        self.g.learn(z if self.kind == "ns" else z[-max(self.w + 1, 12):])
        self.T = self.g.T
        self.m = self.w + 1

    def point(self, Lg, t):
        if self.kind == "tv" and np.ndim(t):                                   # inside the sample: rules of the window before each date
            S_, out = self.S, np.empty(len(Lg))
            l = S_.lab(Lg)
            i0 = l[:, 0]
            A, B_ = l[:, 1:], l[:, :-1]
            same = A == i0[:, None]
            w = same * (np.arange(self.w, 0, -1.) if self.o["wt"] == "yu" else 1.)
            q = w.sum(1)
            return np.where(q > 0, (w * S_.c[B_]).sum(1) / np.where(q > 0, q, 1), S_.c[i0])
        M = self.S.mu(Lg.ravel())
        f = (M @ self.T / M.sum(1)).reshape(Lg.shape)
        if self.kind == "tv":
            return f[:, 0]
        e = Lg[:, :-1] - f[:, 1:]                                              # last errors, newest first
        a = self.o["speed"] * e.mean(1)
        s = 1 + self.o["wid"] * np.minimum(e.std(1) / max(self.S.w.mean(), 1e-12), 2)
        c, v = self.S.c, Lg[:, 0]
        x = np.clip(v - a, self.S.e[0], self.S.e[-1])[:, None]                  # sets moved by a: the same as the value moved back
        W = np.maximum(0, 1 - np.abs(x - c) / (np.gradient(c) * s[:, None])) + 1e-12
        W[(W <= 1e-11).all(1)] = 0
        z = W.sum(1) == 0
        if z.any():
            W[z] = self.S.mu(x[z, 0])
        return (W @ self.T) / W.sum(1) + a

    def parts(self, z, w):
        if self.kind == "tv":
            return []
        n, m = len(z), self.m
        M = self.S.mu(z)
        f = M @ self.T / M.sum(1)
        e = np.r_[np.nan, z[1:] - f[:-1]]
        a = pd.Series(e).rolling(self.w).mean().to_numpy() * self.o["speed"]
        return [("lines", {"Shift of the sets": a}, "How far the sets move", "Mean of the last errors times the speed.")]


NSW = S("wt", "Weights of the rules", {"freq": "By frequency", "chen": "The same", "yu": "Later ones more"})


@fts("ftnonst", "Nonstationary fuzzy sets", [I("win", "Errors remembered", 5, 3, 60), F("speed", "Speed of the shift", .5, 0., 1.5, step=.1), F("wid", "Widening with the errors", .5, 0., 3., step=.1), NSW], "Garibaldi, Jaroszewski and Musikasuwan (2008); Alves, Silva, Severiano, Vieira, Guimarães and Sadaei (2018)", "pyFTS", "The sets move and widen when the rules start to fail", "Levels that drift, so that fixed sets grow old.", "μ_A(x, t) = μ_A((x − a_t)/s_t)", sens=("speed", [0., .3, .6, 1.]), ad=False)
def f_nonst(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Shift(s, o, "ns"), "Nonstationary")


@fts("fttv", "Time-variant fuzzy time series", [I("win", "Window of the rules", 24, 6, 500), S("wt", "Weights of the rules", {"yu": "Later ones more", "freq": "By frequency", "chen": "The same"})], "Song and Chissom (1994); Liu (2009)", "pyFTS", "Rules are learned again from a moving window", "Relations that change: see the test of both halves.", "R(t) from the last w periods", sens=("win", [12, 24, 48]), ad="auto")
def f_tv(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Shift(s, o, "tv"), "Time-variant")


# ==================================================================== probabilities
class Prob(Model):
    """Probabilistic weighted rules (Silva, Sadaei, Ballini and Guimarães): empirical fuzzy frequencies; the forecast is a distribution."""
    own = True

    def learn(self, z):
        S_, p = self.S, int(self.o["p"])
        self.p = self.m = p
        M = S_.mu(z)
        M /= M.sum(1, keepdims=True)
        k, n = S_.k, len(z)
        self.k = k
        if k ** p > 40000:
            raise ModelError("Too many patterns. Use fewer sets or a lower order.")
        A = M[p - 1:n - 1]
        for i in range(1, p):
            A = (A[:, :, None] * M[p - 1 - i:n - 1 - i][:, None, :]).reshape(len(A), -1)
        W = A.T @ M[p:]
        self.pi = A.sum(0) / len(A)                                            # weight of each pattern
        a = self.o["prior"]
        M1 = W.sum(0) / W.sum()
        self.W = (W + a * M1) / (W.sum(1, keepdims=True) + a)
        self.T = self.W @ S_.c
        self.seen = W.sum(1)

    def fire(self, Lg):
        M = self.S.mu(Lg[:, :self.p].ravel())
        M = (M / M.sum(1, keepdims=True)).reshape(len(Lg), self.p, -1)
        A = M[:, 0]
        for i in range(1, self.p):
            A = (A[:, :, None] * M[:, i][:, None, :]).reshape(len(A), -1)
        A = A * (self.pi if self.o["pri"] else 1) + 1e-300
        return A / A.sum(1, keepdims=True)

    def point(self, Lg, t):
        return self.fire(Lg) @ self.T

    def draw(self, Lg, t, r):
        Q = np.cumsum(self.fire(Lg) @ self.W, 1)
        j = np.minimum((r.random(len(Lg))[:, None] > Q).sum(1), self.S.k - 1)
        c, k = self.S.c, self.S.k
        l, h = np.r_[c[0] - self.S.w[0], c[:-1]][j], np.r_[c[1:], c[-1] + self.S.w[-1]][j]
        return r.triangular(l, c[j], h)

    def parts(self, z, w):
        S_ = self.S
        pt = []
        if self.p == 1:
            pt.append(("heat", self.W, S_.names, S_.names, "Fuzzy conditional probabilities", "Probability of the set in the column after the set in the row.", "Next period"))
        q = self.fire(z[::-1][:self.p][None]) @ self.W
        pt.append(("bar", S_.names, q[0], "Probability of each set in the next period", "Probability"))
        g = np.linspace(S_.e[0], S_.e[-1], 300)
        t = Sets(S_.e, "tri").mu(g)
        a = np.trapezoid(t, g, axis=0)
        pt.append(("curves", g, {"Density": (t / a) @ q[0]}, "Density of the next value", "Density", WN[w.how].capitalize()))
        return pt


@fts("ftpw", "Probabilistic weighted fuzzy time series", [I("p", "Order", 1, 1, 3), F("prior", "Weight of the general frequencies", .5, 0., 20., "Rules with few cases lean on the frequencies of the whole sample.", step=.5), B("pri", "Frequent patterns weigh more", False)], "Silva, Sadaei, Ballini and Guimarães (2020)", "pyFTS", "Rules carry probabilities, so the forecast is a whole distribution", "When the band matters as much as the point. The band comes from the rules, not from the errors.", "P(A_j | A_i) = Σ μ_i(y_t) μ_j(y_{t+1}) / Σ μ_i(y_t)", can=dict(dens=1), sens=("p", [1, 2]), ad=False)
def f_pw(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Prob(s, o), "Probabilistic")


# ==================================================================== richer sets
class Rich(Model):
    """Intuitionistic, hesitant, picture, neutrosophic and interval type-2 sets. Rules by the score of the sets."""

    def __init__(self, st, o, kind):
        super().__init__(st, o)
        self.kind = kind

    def grades(self, v):
        """Membership, non-membership, third grade: N x sets each."""
        o, S_ = self.o, self.S
        m = S_.mu(v)
        if self.kind == "int":                                                 # Sugeno's or Yager's complement
            nu = (1 - m) / (1 + o["lam"] * m) if o["comp"] == "su" else np.maximum(1 - m ** o["yag"], 0) ** (1 / o["yag"])
            return m, nu, 1 - m - nu
        if self.kind == "hes":                                                 # several degrees for the same value
            G = [m] + [q.mu(v) if q.k == S_.k else m for q in self.alt]
            w = 1 / len(G)
            return (1 - np.prod([(1 - np.minimum(g, 1 - 1e-12)) ** w for g in G], 0) if o["agg"] == "wa" else np.prod([np.maximum(g, 1e-12) ** w for g in G], 0)), None, np.std(G, 0)
        if self.kind == "pic":                                                 # yes, abstain, no; the rest refuses
            ne = o["neu"] * 4 * m * (1 - m) / 2
            po = m * (1 - ne)
            no = (1 - m) * (1 - ne) / (1 + o["lam"] * m)
            return po, no, ne
        if self.kind == "neu":                                                 # truth, falsity, indeterminacy: independent of each other
            u = S_.mu(v, wide=1 + o["ind"])
            return m, 1 - u, np.clip(u - m, 0, 1)
        return m, None, None

    def score(self, v):
        a, b, c = self.grades(v)
        if self.kind == "int":
            s = np.maximum(a - b, 0) + self.o["hes"] * np.maximum(c, 0)
        elif self.kind == "hes":
            s = a * (1 - c)
        elif self.kind == "pic":
            s = np.maximum(a - b, 0) + .5 * c
        else:
            s = np.maximum((2 + a - c - b) / 3 - .5, 0)
        s = np.where(s.sum(1, keepdims=True) > 1e-9, s, a)
        s = s ** self.o["sharp"]
        return s / s.sum(1, keepdims=True)

    def learn(self, z):
        if self.kind == "hes":
            k = self.S.k
            self.alt = []
            for h, f in (("freq", self.S.mf), ("grid", "gauss"), ("fcm", "gauss")):
                try:
                    q = Sets(edges(z, h, k), f)
                    if q.k == k:
                        self.alt.append(q)
                except (ModelError, ValueError):
                    pass
        A = self.score(z)
        W = A[:-1].T @ A[1:]
        W[W.sum(1) < 1e-9] = np.eye(self.S.k)[W.sum(1) < 1e-9]
        self.W = W / W.sum(1, keepdims=True)
        m = A.sum(0)                                                           # value of a set: mean of its members
        self.cv = np.where(m > .5, A.T @ z / np.maximum(m, 1e-12), self.S.c) if self.kind == "hes" else self.S.c
        self.T = self.W @ self.cv

    def point(self, Lg, t):
        return self.score(Lg[:, 0]) @ self.T

    def parts(self, z, w):
        g = np.linspace(self.S.e[0], self.S.e[-1], 300)
        a, b, c = self.grades(g)
        i = self.S.k // 2
        n = {"int": ("Membership", "Non-membership", "Hesitation"), "hes": ("Joined membership", "", "Disagreement of the degrees"), "pic": ("Yes", "No", "Neutral"), "neu": ("Truth", "Falsity", "Indeterminacy")}[self.kind]
        C = {n[0]: a[:, i]} | ({n[1]: b[:, i]} if b is not None else {}) | {n[2]: c[:, i]}
        q = self.grades(z[-1:])
        T = pd.DataFrame({"Set": self.S.names, n[0]: q[0][0]} | ({n[1]: q[1][0]} if b is not None else {}) | {n[2]: q[2][0], "Weight of its rule": self.score(z[-1:])[0], "Value of its rule": self.T})
        return [("curves", g, C, f"Grades of the set {self.S.names[i]}", "Grade", WN[w.how].capitalize()), ("table", T, "The last value in all sets"), ("heat", self.W, self.S.names, self.S.names, "Weights of the relations", "", "Next period")]


SH = F("sharp", "Sharpness of the rules", 1., .2, 6., "Large: only the strongest set answers.", step=.2)


@fts("ftint", "Intuitionistic fuzzy time series", [S("comp", "Non-membership", {"su": "Sugeno's complement", "ya": "Yager's complement"}), F("lam", "λ of Sugeno", 1., 0., 10., step=.5), F("yag", "w of Yager", .8, .2, 1., step=.1), F("hes", "Weight of the hesitation", .5, 0., 1., step=.1), SH], "Atanassov (1986); Joshi and Kumar (2012); Kumar and Gangwar (2016)", "", "Each value belongs, does not belong, and leaves some doubt", "Data of doubtful quality.", "0 ≤ μ + ν ≤ 1,  π = 1 − μ − ν", sens=("lam", [0., 1., 3.]))
def f_int(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Rich(s, o, "int"), "Intuitionistic")


@fts("fthes", "Hesitant fuzzy time series", [S("agg", "Joining the degrees", {"wa": "Hesitant weighted averaging", "wg": "Hesitant weighted geometric"}), SH], "Torra (2010); Bisht and Kumar (2016)", "", "Several ways to build the sets, each with its own degree, joined by an operator", "When you cannot decide between equal and unequal intervals.", "h = {μ₁, μ₂, …};  1 − Π(1 − μ_l)^{w_l}", sens=("agg", ["wa", "wg"]))
def f_hes(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Rich(s, o, "hes"), "Hesitant")


@fts("ftpic", "Picture fuzzy time series", [F("neu", "Room for the neutral grade", .5, 0., 1., step=.1), F("lam", "λ of the negative grade", 1., 0., 10., step=.5), SH], "Cuong (2014); Egrioglu, Bas, Yolcu and Chen (2020)", "", "Yes, neutral, no and refusal", "Survey-like data where many answers are neutral.", "0 ≤ μ + η + ν ≤ 1", sens=("neu", [0., .3, .6, 1.]))
def f_pic(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Rich(s, o, "pic"), "Picture")


@fts("ftneu", "Neutrosophic time series", [F("ind", "Width of the indeterminate zone", .4, 0., 2., step=.1), SH], "Smarandache (1998); Abdel-Basset, Chang, Mohamed and Smarandache (2019)", "", "Truth, indeterminacy and falsity are independent grades", "Data with unclear borders between the sets.", "score = (2 + T − I − F)/3", sens=("ind", [0., .4, 1.]))
def f_neu(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Rich(s, o, "neu"), "Neutrosophic")


class Type2(Model):
    """Interval type-2 sets: every membership is a band; the answer is an interval (Karnik and Mendel) and its middle."""

    def learn(self, z):
        g = Groups(self.S, {"fire": "hard", "c": 1.1}, self.o["wt"])
        g.learn(z)
        self.T, self.W = g.T, g.W
        self.lo, self.up = np.empty(self.S.k), np.empty(self.S.k)
        for i in range(self.S.k):
            q = np.array(g.seq[i], int)
            j = q if len(q) else np.array([i])
            m, s = self.T[i], self.o["fou"] * (self.S.c[j].std() + self.S.w[i] / 4)
            self.lo[i], self.up[i] = m - s, m + s
        self.fit_ = one(self, z)

    def band(self, v):
        U = self.S.mu(v, wide=1 + self.o["fou"])
        L_ = self.S.mu(v, wide=max(1 - self.o["fou"], .05)) * (1 - self.o["fou"] / 2)
        return np.minimum(L_, U), U

    @staticmethod
    def km(x, L_, U, right):
        """Ends of the type-reduced set, by checking every switch point. x: rule values, sorted here."""
        o = np.argsort(x)
        x, L_, U = x[o], L_[:, o], U[:, o]
        A, B_ = (L_, U) if right else (U, L_)
        ca, cb = np.cumsum(A, 1), np.cumsum(B_[:, ::-1], 1)[:, ::-1]
        xa, xb = np.cumsum(A * x, 1), np.cumsum((B_ * x)[:, ::-1], 1)[:, ::-1]
        N, D = xb[:, :1], cb[:, :1]
        N, D = np.column_stack([N, xa + np.column_stack([xb[:, 1:], np.zeros(len(L_))])]), np.column_stack([D, ca + np.column_stack([cb[:, 1:], np.zeros(len(L_))])])
        with np.errstate(all="ignore"):
            R = np.where(D > 1e-12, N / D, np.nan)
        return np.nanmax(R, 1) if right else np.nanmin(R, 1)

    def ends(self, v):
        L_, U = self.band(v)
        return self.km(self.lo, L_, U, False), self.km(self.up, L_, U, True)

    def point(self, Lg, t):
        a, b = self.ends(Lg[:, 0])
        return (a + b) / 2

    def parts(self, z, w):
        g = np.linspace(self.S.e[0], self.S.e[-1], 300)
        L_, U = self.band(g)
        i = self.S.k // 2
        a, b = self.ends(z[:-1])
        cov = np.mean((z[1:] >= a) & (z[1:] <= b))
        return [("curves", g, {"Upper membership": U[:, i], "Lower membership": L_[:, i]}, f"Footprint of uncertainty of {self.S.names[i]}", "Membership", WN[w.how].capitalize()),
                ("lines", {"Width of the type-reduced interval": np.r_[np.nan, b - a]}, "How sure the rules are", f"The interval of the rules held {100 * cov:.0f}% of the next values. It shows the doubt of the sets, and is not a prediction interval.")]


@fts("fttype2", "Type-2 fuzzy time series", [F("fou", "Width of the footprint", .3, 0., .9, "0: ordinary sets", step=.05), S("wt", "Weights of the rules", {"freq": "By frequency", "chen": "The same", "yu": "Later ones more"})], "Huarng and Yu (2005); Karnik and Mendel (2001); Bajestani and Zare (2011)", "", "The memberships themselves are uncertain, so the rules answer with an interval", "Noisy data where the sets cannot be drawn sharply.", "μ(x) ∈ [μ̲(x), μ̄(x)];  ŷ = (y_l + y_r)/2", sens=("fou", [0., .2, .4, .6]))
def f_type2(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Type2(s, o), "Type-2")
