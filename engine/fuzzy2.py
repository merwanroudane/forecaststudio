"""Fuzzy time series with other series, chosen intervals and ensembles; fuzzy regression; fuzzy ARIMA; networks on fuzzy sets; fuzzy hybrids.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from scipy import optimize
from .linear import ints
from . import arima as am, hybrid as hb, mlf
from .base import ModelError
from .fc import B, F, Fc, I, L, S, TAUS, method
from .fuzzy import FIRE, KA, PART, SIMO, VAR, WN, Comp, Groups, High, Model, Prob, Sets, Work, edges, fcm, fts, one, opts, run, show, tidy, umem, validity


# ==================================================================== other series
class Multi(Model):
    """Rules on the present sets of the target and of the predictors; every rule answers by its degree."""

    def __init__(self, st, o, w, d):
        super().__init__(st, o)
        self.xn = list(d.xn) if d.X is not None else []
        if not self.xn:
            raise ModelError("This method needs at least one predictor. Choose it at the top of the page.")
        self.off = w.off
        X = np.vstack([d.X, d.Xf]) if d.Xf is not None else np.vstack([d.X, np.repeat(d.X[-1:], 400, 0)])
        if o["xvar"] == "dif" or (o["xvar"] == "auto" and w.how != "lev"):
            X = np.vstack([np.zeros((1, X.shape[1])), np.diff(X, axis=0)])
        self.X = X[w.off:]
        self.lead = 0 if o["lead"] == "same" and d.Xf is not None and not getattr(d, "past", False) else 1
        self.p = int(o["p"])
        self.m = self.p

    def learn(self, z):
        n = len(z)
        self.Q = [Sets(edges(self.X[:n, j], self.o["xpart"], self.o["kx"], 1), "tri") if len(np.unique(self.X[:n, j])) > 3 else None for j in range(len(self.xn))]
        t = np.arange(self.p, n)
        Lg = np.column_stack([z[self.p - 1 - i:n - 1 - i] for i in range(self.p)])
        K = np.column_stack([self.S.lab(Lg)] + [self._xl(j, t) for j in range(len(self.xn))])
        self.R, i = np.unique(K, axis=0, return_inverse=True)
        i = np.ravel(i)
        self.n = np.bincount(i)
        w = np.ones(n - self.p) if self.o["wt"] == "fr" else np.arange(1., n - self.p + 1)
        self.v = np.bincount(i, w * z[t]) / np.bincount(i, w) if self.o["cq"] == "mean" else np.bincount(i, w * self.S.c[self.S.lab(z[t])]) / np.bincount(i, w)

    def _xl(self, j, t):
        x = self.X[np.minimum(np.asarray(t) - self.lead, len(self.X) - 1), j]
        return self.Q[j].lab(x) if self.Q[j] else np.round(x * 1e6).astype(np.int64)

    def point(self, Lg, t):
        t = np.broadcast_to(np.asarray(t), len(Lg))
        W = np.ones((len(Lg), len(self.R)))
        for i in range(self.p):
            W *= self.S.mu(Lg[:, i])[:, self.R[:, i]] + 1e-6
        for j in range(len(self.xn)):
            if self.Q[j]:
                x = self.X[np.minimum(t - self.lead, len(self.X) - 1), j]
                u, k = np.unique(x, return_inverse=True)
                W *= (self.Q[j].mu(u)[:, self.R[:, self.p + j]] + 1e-3)[np.ravel(k)]
            else:
                W *= np.where(self._xl(j, t)[:, None] == self.R[:, self.p + j], 1, 1e-3)
        W *= self.n / (self.n + self.o["few"])
        return W @ self.v / W.sum(1)

    def parts(self, z, w):
        o = np.argsort(-self.n)[:25]
        nm = [f"present set{'' if i == 0 else f', {i} before'}" for i in range(self.p)]
        T = [{"If": " and ".join([f"{nm[i]} is {self.S.names[self.R[q, i]]}" for i in range(self.p)] + [f"{self.xn[j]} is " + (f"B{self.R[q, self.p + j] + 1}" if self.Q[j] else f"{self.R[q, self.p + j] / 1e6:g}") for j in range(len(self.xn))]), "Then": self.v[q], "Cases": int(self.n[q])} for q in o]
        pt = [("table", pd.DataFrame(T), f"The {len(o)} rules with most cases, of {len(self.R)}", "Predictors are taken in the same period as the target." if not self.lead else "Predictors are taken one period before the target.")]
        rows = []
        f0 = one(self, z)
        g = np.isfinite(f0)
        e0 = np.sqrt(np.mean((z - f0)[g] ** 2))
        r = np.random.default_rng(1)
        X = self.X
        for j, q in enumerate(self.xn):
            self.X = X.copy()
            self.X[:len(z), j] = X[:len(z), j][r.permutation(len(z))]
            rows.append({"Predictor": q, "Sets": self.Q[j].k if self.Q[j] else len(np.unique(X[:len(z), j])), "Rise of the error when shuffled, %": 100 * (np.sqrt(np.mean((z - one(self, z))[g] ** 2)) / e0 - 1)})
        self.X = X
        pt.append(("table", pd.DataFrame(rows), "What the predictors bring", "Inside the sample."))
        for j, q in enumerate(self.xn[:3]):
            if self.Q[j]:
                x = np.linspace(self.Q[j].e[0], self.Q[j].e[-1], 300)
                M = self.Q[j].mu(x)
                pt.append(("curves", x, {f"B{i + 1}": M[:, i] for i in range(self.Q[j].k)}, f"Fuzzy sets of {q}", "Membership", q))
        return pt


@fts("ftmulti", "Fuzzy time series with predictors", [I("p", "Order", 1, 1, 4), S("lead", "Predictors", {"same": "Of the same period (their future is needed)", "lag": "Of the period before"}), S("xvar", "Predictors enter as", {"auto": "Changes when the target is in changes", "lev": "Levels", "dif": "Changes"}), S("xpart", "Intervals of the predictors", {k: PART[k] for k in ("freq", "grid", "fcm", "km")}), I("kx", "Sets for each predictor", 4, 2, 15), S("wt", "Cases weigh", {"fr": "The same", "yu": "Later ones more"}), S("cq", "Conclusion of a rule", {"mean": "Mean of its cases", "mid": "Middles of the intervals"}), F("few", "Caution with rare rules", 1., 0., 20., "A rule with n cases weighs n/(n + this).", step=.5)],
     "Lee, Wang, Chen and Leu (2006); Yu and Huarng (2008); Silva, Severiano, de Oliveira e Silva and Guimarães (2019)", "pyFTS", "Two or more factors: rules join the sets of the target with those of other series", "When another series moves together with the target.", "A_i(t), B_j(t) → A_k(t+1)", x=2, sens=("kx", [2, 4, 6]), ksel=False)
def f_multi(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Multi(s, o, w, d), "Predictors")


# ==================================================================== clusters in several dimensions
class Clus(Model):
    """Fuzzy clusters of patterns of the last values together with the next one."""

    def __init__(self, st, o, d):
        super().__init__(st, o)
        self.p = self.m = int(o["p"])
        self.seed = d.seed

    def learn(self, z):
        p, n = self.p, len(z)
        A = np.column_stack([z[p - 1 - i:n - 1 - i] for i in range(p)] + [z[p:]])
        self.T_ = []
        ks = [self.o["cl"]] if self.o["cl"] else [k for k in range(2, 11) if k < len(A) // 5] or [2]
        best = None
        for k in ks:
            C, U = fcm(A, k, self.o["m"], seed=self.seed)
            v = validity(A, C, U, self.o["m"])
            self.T_.append((k,) + v)
            if best is None or v[2] < best[0]:
                best = v[2], C, U
        self.C, self.U = best[1], best[2]
        self.h = np.maximum(1e-9, np.min([np.abs(np.subtract.outer(self.C[:, 0], self.C[:, 0]))[i][np.arange(len(self.C)) != i].min() for i in range(len(self.C))]))
        if self.o["con"] == "lin":                                             # a line in each cluster
            Q = np.column_stack([np.ones(len(A)), A[:, :-1]])
            W = self.U ** self.o["m"]
            self.b = np.array([np.linalg.lstsq(Q * np.sqrt(W[:, [i]]), A[:, -1] * np.sqrt(W[:, i]), rcond=None)[0] for i in range(len(self.C))])

    def point(self, Lg, t):
        U = umem(Lg[:, :self.p], self.C[:, :-1], self.o["m"])
        return U @ self.C[:, -1] if self.o["con"] == "cen" else (U * (np.column_stack([np.ones(len(Lg)), Lg[:, :self.p]]) @ self.b.T)).sum(1)

    def parts(self, z, w):
        N = [("Present value" if i == 0 else f"{i} before") for i in range(self.p)] + ["Next value"]
        return [("table", pd.DataFrame(self.C, columns=N).assign(**{"Share of the cases, %": 100 * self.U.mean(0)}), "Centres of the clusters"), ("table", pd.DataFrame(self.T_, columns=["Clusters", "Partition coefficient", "Partition entropy", "Xie and Beni"]), "Number of clusters", "The smallest value of Xie and Beni is taken. A partition coefficient near 1 means clear clusters."),
                ("lines", {f"Cluster {i + 1}": np.r_[np.full(self.p, np.nan), self.U[:, i]] for i in range(min(len(self.C), 6))}, "Membership of each period in the clusters")]


@fts("ftclus", "Fuzzy clusters of patterns", [I("p", "Values in a pattern", 2, 1, 12), I("cl", "Clusters", 0, 0, 30, "0: the number with the best Xie and Beni value"), F("m", "Fuzziness", 2., 1.1, 4., step=.1), S("con", "Conclusion", {"lin": "A line in each cluster", "cen": "The centre"})], "Bezdek (1981); Cheng, Cheng and Wang (2008); Li, Cheng and Lin (2008)", "pyFTS, fclust", "No intervals: past patterns form fuzzy clusters, and each cluster tells what follows", "When equal intervals describe the data badly.", "u_ik = 1/Σ_j (d_ik/d_jk)^{2/(m−1)}", sens=("p", [1, 2, 3, 4]), ksel=False)
def f_clus(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Clus(s, o, d), "Clusters")


# ==================================================================== searched intervals
RULE = {"chen": "Chen", "yu": "Yu", "freq": "Efendi and Ismail", "trend": "Cheng", "hu": "Huarng's direction", "singh": "Singh", "high": "Second order", "pw": "Probabilistic"}


def rule(k, s, o):
    if k in ("hu", "singh"):
        return Comp(s, o | {"wt": "fr"}, k)
    if k == "high":
        return High(s, o | {"p": 2, "wt": "fr"})
    if k == "pw":
        return Prob(s, o | {"p": 1, "prior": .5, "pri": False})
    return Groups(s, o | {"fire": "soft" if o.get("fire") == "soft" else "hard", "c": 1.1}, k)


@method("ftopt", "Intervals found by a swarm or by evolution", "fuz", [S("var", "What the sets describe", VAR), S("how", "Search", {k: mlf.SEARCH[k] for k in ("pso", "ga", "de", "gwo", "woa", "ssa", "tpe", "rand")}), S("rule", "Rules", RULE), I("k", "Fuzzy sets", 7, 3, 30), S("mf", "Shape of the sets", {"tri": "Triangular", "gauss": "Gaussian"}), I("trials", "Intervals tried", 300, 30, 5000, quick=80, deep=1500, step=10)] + SIMO,
        "Kuo et al. (2009); Chen and Chung (2006); Lee, Wang and Chen (2008); Egrioglu (2014)", "pyFTS (hyperparam)", "The borders of the intervals are searched so that the rules forecast best", "When results change much with the intervals.",
        ["Start from equal intervals.", "Move the borders with the chosen algorithm.", "Judge each set of borders by its one-step errors on blocks that the rules did not see.", "Learn the rules with the best borders and forecast."], "min_e Σ (y_t − ŷ_t(e₁, …, e_{k−1}))²", dict(nonlin=1), 0, 18, 1, ("k", [5, 7, 10]))
def f_opt(y, H, d, o):
    w = Work(y, o["var"], d.s)
    z = w.z
    n, k = len(z), min(o["k"], max(3, len(z) // 4))
    a, b = z.min() - .05 * np.ptp(z), z.max() + .05 * np.ptp(z)
    cut = [n * 3 // 5, n * 4 // 5, n]

    def dec(u):
        g = np.r_[.15 + u[:k]]                                                  # lengths: never empty, always in order
        return np.r_[a, a + (b - a) * np.cumsum(g)[:-1] / g.sum(), b]

    def loss(u, e=None):
        e = dec(u) if e is None else e
        v = 0.
        for q in range(2):
            c = cut[q]
            M = rule(o["rule"], Sets(e, o["mf"]), {})
            M.learn(z[:c])
            f = one(M, z[:cut[q + 1]])
            v += ((z[c:cut[q + 1]] - f[c:]) ** 2).sum()
        return v / (n - cut[0])
    if d.state and "e" in d.state:
        e, T = d.state["e"].copy(), None
        e[0], e[-1] = min(e[0], a), max(e[-1], b)
    else:
        u, T = mlf.search(loss, k, o["how"], o["trials"], d.rng(), d.cb)
        e = dec(np.clip(u, 0, 1))
    E0 = np.linspace(a, b, k + 1)
    l0, l1 = loss(None, E0), loss(None, e)
    if l0 <= l1:
        e = E0
    oo = {"var": w.how, "part": "grid", "k": k, "mf": o["mf"], "sim": o["sim"]}

    from . import fuzzy as fz
    keep = fz.edges
    try:
        fz.edges = lambda zz, how, kk, seed=1: e                               # the borders that were found
        r = fz.run(y, H, d, oo, lambda s, q, w_: rule(o["rule"], s, q), "Searched")
    finally:
        fz.edges = keep
    r.label += f", {RULE[o['rule']]} rules, {mlf.SEARCH[o['how']].lower()}"
    r.state = {"e": e}
    if d.show:
        q = [("table", pd.DataFrame({"Borders": ["Equal intervals", "Found by the search"], "One-step RMSE on unseen blocks": np.sqrt([l0, l1])}), "What the search brings", "The search saw these blocks, so its number is too good. The test period shows the truth." + (" Equal intervals were kept: nothing better was found." if l0 <= l1 else ""))]
        if T:
            q.append(("line", np.arange(1., len(T) + 1), np.sqrt(np.minimum.accumulate([t[0] for t in T])), "Best error found so far", "Intervals tried", "RMSE"))
        r.parts = q + r.parts
    return r


# ==================================================================== ensembles
@method("ftens", "Ensemble of fuzzy time series", "fuz", [S("var", "What the sets describe", VAR), L("ks", "Numbers of sets", "5, 7, 9, 12, 16"), S("rules", "Rules", {"mix": "Chen, Yu, Efendi, Huarng, probabilistic", "yu": "Only Yu", "pw": "Only probabilistic"}), S("parts", "Intervals", {"two": "Equal length and equal frequency", "grid": "Equal length", "all": "Equal length, equal frequency, clusters"}), S("w", "Weights", {"best": "Mean of the best third", "mean": "Mean", "med": "Median", "inv": "Inverse squared errors", "exp": "Exponential weights"})] + SIMO,
        "Silva, Alves, Severiano, Vieira, Guimarães and Sadaei (2018); Aladag, Egrioglu and Yolcu (2014)", "pyFTS (ensemble)", "Many fuzzy models with other intervals and rules answer together", "To avoid the choice of the intervals.", ["Build all combinations of rules, intervals and numbers of sets.", "Measure each on the last quarter, learned from the rest.", "Weigh them, learn again from the whole sample, and forecast together."], "ŷ = Σ w_m ŷ_m", dict(nonlin=1), 0, 18, 1, ("w", ["best", "mean", "med", "inv"]))
def f_ens(y, H, d, o):
    w = Work(y, o["var"], d.s)
    z = w.z
    n = len(z)
    c = max(14, n * 3 // 4)
    C = [(r, p, int(k)) for r in {"mix": ["chen", "yu", "freq", "hu", "pw"], "yu": ["yu"], "pw": ["pw"]}[o["rules"]] for p in {"two": ["grid", "freq"], "grid": ["grid"], "all": ["grid", "freq", "fcm"]}[o["parts"]] for k in ints(o["ks"], "Numbers of sets") if 2 < k < c / 2]
    if not C:
        raise ModelError("Type at least one number of sets below half of the sample.")
    mk = lambda q, zz: rule(q[0], Sets(edges(zz, q[1], q[2], d.seed)), {"wt": "fr"})
    E, G = [], []
    for q in C:
        try:
            M = mk(q, z[:c])
            M.learn(z[:c])
            e = np.mean((z[c:] - one(M, z)[c:]) ** 2)
            M = mk(q, z)
            M.learn(z)
        except (ModelError, ValueError, np.linalg.LinAlgError):
            continue
        E.append(e), G.append((q, M))
    E = np.array(E)
    m = len(E)
    if o["w"] == "best":
        W = (np.argsort(np.argsort(E)) < max(1, m // 3)).astype(float)
    elif o["w"] == "inv":
        W = 1 / np.maximum(E, 1e-300)
    elif o["w"] == "exp":
        W = np.exp(-.5 * (E - E.min()) * (n - c) / max(E.min(), 1e-300))
    else:
        W = np.ones(m)
    W = W / W.sum()

    class Join(Model):
        m = max(q[1].m for q in G)

        def point(self, Lg, t):
            P = np.array([q[1].point(Lg, t) for q in G])
            return np.median(P, 0) if o["w"] == "med" else W @ P

        def learn(self, zz):
            pass

        def parts(self, z_, w_):
            r = np.argsort(E)
            return [("table", pd.DataFrame([{"Rules": RULE[G[i][0][0]], "Intervals": PART[G[i][0][1]], "Sets": G[i][1].S.k, "Error, last quarter": np.sqrt(E[i]), "Weight, %": 100 * W[i] if o["w"] != "med" else np.nan} for i in r[:30]]), f"The members, best first ({m} in all)"), ("table", pd.DataFrame({"": ["Best member", "Median member", "Worst member"], "Error, last quarter": np.sqrt([E.min(), np.median(E), E.max()])}), "How much depends on the choices", "The distance between the best and the worst shows what is at stake when only one model is used.")]
    r = run(y, H, d, {"var": w.how, "part": "grid", "k": 0, "mf": "tri", "sim": o["sim"]}, lambda s, q, w_: Join(s, q), "Ensemble")
    r.label = f"{m} fuzzy models on the {WN[w.how]}"
    return r


# ==================================================================== fuzzy regression
def tanaka(X, y, h=0., goal="tan", centre=None):
    """Possibilistic regression (Tanaka, Uejima and Asai 1982; Tanaka 1987): symmetric triangular coefficients; every case inside the band at level h.
    goal: total width of the bands (tan) or squares of the distance to the centre plus width (quad)."""
    n, k = X.shape
    A = np.abs(X)
    q = 1 - h
    if goal == "tan":
        c = np.r_[np.zeros(2 * k), A.sum(0)]                                   # centre = p - m, spreads >= 0
        G = np.vstack([np.hstack([-X, X, -q * A]), np.hstack([X, -X, -q * A])])
        r = optimize.linprog(c, A_ub=G, b_ub=np.r_[-y, y], bounds=[(0, None)] * (3 * k), method="highs")
        if r.status != 0:
            raise ModelError("The fuzzy regression has no solution with these inputs.")
        return r.x[:k] - r.x[k:2 * k], r.x[2 * k:]
    a = np.linalg.lstsq(X, y, rcond=None)[0] if centre is None else centre     # centre by least squares, then the smallest spreads that hold all cases
    e = np.abs(y - X @ a)
    r = optimize.linprog(A.sum(0), A_ub=-q * A, b_ub=-e, bounds=[(0, None)] * k, method="highs")
    if r.status != 0:
        raise ModelError("The fuzzy regression has no solution with these inputs.")
    return a, r.x


def diamond(X, y, s):
    """Fuzzy least squares (Diamond 1988): crisp inputs, fuzzy output with spread s."""
    a = np.linalg.lstsq(X, y, rcond=None)[0]
    c, _ = optimize.nnls(np.abs(X), s)
    return a, c


def possib(out_n, a, c, names):
    return pd.DataFrame({"Coefficient": names, "Centre": a, "Spread": c, "Lowest possible": a - c, "Highest possible": a + c})


def _fz_out(y, H, X, Xf, names, a, c, d, h, label, out=(), extra=()):
    """Point, band and quantiles. The band of possibility is a triangle, not a probability; its quantiles use the triangle scaled to its area."""
    f, w = X @ a, np.abs(X) @ c
    m, s = Xf @ a, np.maximum(np.abs(Xf) @ c, 1e-12)
    t = TAUS
    tr = np.where(t < .5, -1 + np.sqrt(2 * t), 1 - np.sqrt(2 * (1 - t)))
    Q = m[:, None] + s[:, None] * tr[None]
    pt = []
    if d.show:
        n = len(y)
        mb = np.clip(1 - np.abs(y[-len(f):] - f) / np.maximum(w, 1e-12), 0, 1)
        pad = lambda v: np.r_[np.full(n - len(v), np.nan), v]
        pt = [("table", possib(0, a, c, names), "Fuzzy coefficients", "Each coefficient is a triangle: its centre and what is still possible on both sides. Spread 0: an ordinary number."),
              ("band", pad(f), pad(f - w), pad(f + w), "Band of possibility in the sample"),
              ("table", pd.DataFrame({"Item": ["Mean width of the band", "Mean width, % of the range of the series", "Mean membership of the cases", "Cases left out"], "Value": [2 * w.mean(), 200 * w.mean() / np.ptp(y), mb.mean(), float(len(out))]}), "Quality of the band", "A narrow band with high memberships is best. One outlier widens the whole band."),
              ("table", pd.DataFrame({"Periods ahead": range(1, H + 1), "Lowest possible": m - s, "Centre": m, "Highest possible": m + s}), "Possible values"), *extra]
    return Fc(m, fit=np.r_[np.full(len(y) - len(f), np.nan), f], q=Q, k=len(a), label=label, parts=pt)


HL = F("h", "Level h", 0., 0., .9, "Degree to which every case must belong to the band. Larger values give wider bands.", step=.05)
OUTL = F("trim", "Cases that may be left out, %", 0., 0., 20., "Ishibuchi and Tanaka: the cases that widen the band most are dropped.", step=1.)


def trimmed(X, y, h, goal, share, centre=None):
    i = np.arange(len(y))
    out = []
    a, c = tanaka(X, y, h, goal, centre)
    for _ in range(int(len(y) * share / 100)):
        w = np.abs(X[i]) @ c
        e = np.abs(y[i] - X[i] @ a)
        j = int(np.argmax(np.where(w > 0, e / np.maximum(w, 1e-300), e)))
        out.append(i[j])
        i = np.delete(i, j)
        a, c = tanaka(X[i], y[i], h, goal, centre)
    return a, c, out


@method("fzreg", "Fuzzy regression on trend, season and lags", "fuz", [S("goal", "Estimator", {"quad": "Least squares centre, smallest spreads that hold all cases", "tan": "Tanaka: smallest band that holds all cases", "dia": "Diamond: fuzzy least squares"}), S("trend", "Trend", {"lin": "Linear", "quad": "Quadratic", "no": "None"}), B("seas", "Season", True), I("p", "Lags", 1, 0, 24), HL, OUTL],
        "Tanaka, Uejima and Asai (1982); Tanaka (1987); Diamond (1988); Chang and Ayyub (2001)", "fuzzyreg", "Coefficients are fuzzy numbers, so the forecast is a band of what is possible", "Few data, or relations that are vague and not random.", ["Put trend, season, lags and predictors in a regression.", "Find centres and spreads of the coefficients so that the band holds the cases.", "Forecast with the own values for later periods."], "Ỹ = Ã₀ + Ã₁x₁ + …,  Ã = (a, c)", dict(trend=1, season=1), 1, 15, 0, ("goal", ["tan", "quad", "dia"]))
def f_reg(y, H, d, o):
    n, p, s = len(y), o["p"], d.s
    t = np.arange(n + H)
    C, N = [np.ones(n + H)], ["Constant"]
    if o["trend"] != "no":
        C.append(t / n), N.append("Trend")
    if o["trend"] == "quad":
        C.append((t / n) ** 2), N.append("Trend squared")
    if o["seas"] and s > 1 and n > 3 * s:
        for k in range(1, min(s // 2, 4) + 1):
            for nm, g in (("cos", np.cos), ("sin", np.sin)):
                if not (nm == "sin" and 2 * k == s):
                    C.append(g(2 * np.pi * k * t / s)), N.append(f"Season, {nm} {k}")
    D = np.column_stack(C)
    if d.X is not None and d.Xf is not None:
        D, N = np.column_stack([D, np.vstack([d.X, d.Xf])]), N + list(d.xn)
    Lz = np.column_stack([y[p - 1 - i:n - 1 - i] for i in range(p)]) if p else np.zeros((n, 0))
    X, Y = np.column_stack([D[p:n], Lz]), y[p:]
    N += [f"Lag {i + 1}" for i in range(p)]
    if len(Y) < X.shape[1] + 5:
        raise ModelError("Too many inputs for this sample. Choose fewer lags or no season.")
    sc = np.maximum(np.abs(X).max(0), 1e-12)
    out = []
    if o["goal"] == "dia":
        e = np.abs(Y - X / sc @ np.linalg.lstsq(X / sc, Y, rcond=None)[0])
        a, c = diamond(X / sc, Y, pd.Series(e).rolling(max(5, s), min_periods=1, center=True).mean().to_numpy() * 2)
    else:
        a, c, out = trimmed(X / sc, Y, o["h"], o["goal"], o["trim"])
    a, c = a / sc, c / sc
    z = list(y)
    R = []
    for h in range(H):
        r = np.r_[D[n + h], [z[-1 - i] for i in range(p)]]
        R.append(r)
        z.append(float(np.clip(r @ a, y.min() - 3 * np.ptp(y), y.max() + 3 * np.ptp(y))))
    return _fz_out(y, H, X, np.array(R), N, a, c, d, o["h"], f"{len(a)} fuzzy coefficients", out)


@method("fzarima", "Fuzzy ARIMA", "fuz", [HL, F("trim", "Cases that may be left out, %", 5., 0., 20., "Tseng, Tzeng, Yu and Yuan drop the cases that widen the band most.", step=1.), S("goal", "Centres", {"quad": "Of the ARIMA model; then the smallest spreads", "tan": "Chosen together with the spreads (Tanaka)"}, help="The second choice looks for the narrowest band and can give poor centres.")],
        "Tseng, Tzeng, Yu and Yuan (2001); Tseng and Tzeng (2002)", "", "The coefficients of an ARIMA model become fuzzy numbers", "Fewer data than ARIMA needs, and interest in the best and the worst that is possible.", ["Choose and estimate an ARIMA model.", "Write it as a regression on its own lags and errors.", "Give each coefficient a centre and a spread, so that the band holds the cases.", "Leave out the cases that widen the band most, if allowed."], "W̃_t = φ̃₁W_{t−1} + … − θ̃₁a_{t−1} − …", dict(trend=1, season=1), 0, 25, 1, ("h", [0., .25, .5]))
def f_fzarima(y, H, d, o):
    s = d.s if d.s <= 24 else 1
    if d.state and "ord" in d.state:                                           # the order chosen at the first date is kept
        q0 = d.state["ord"]
        m = am.Arima(y, q0[0], q0[1], s, None, (), q0[2], "CSS").fit()
    else:
        m = am.auto(y, s)[0]
    keep = {"ord": (tuple(m.order), tuple(m.seas), bool(m.trend))}
    e = np.nan_to_num(np.asarray(m.e, float))
    n = len(y)
    (p, dd, q), (P, D_, Q) = tuple(m.order)[:3], tuple(getattr(m, "seas", (0, 0, 0)))[:3]
    w = am.difference(y, dd, D_, s)
    k = n - len(w)
    A_, B__ = np.asarray(m.phi, float), np.asarray(m.theta, float)               # with the seasonal terms multiplied out
    al, ml_ = [i + 1 for i in np.flatnonzero(np.abs(A_) > 1e-12)], [i + 1 for i in np.flatnonzero(np.abs(B__) > 1e-12)]
    g = max(al + ml_ + [0])
    ee = e[-len(w):]
    if len(w) - g < len(al) + len(ml_) + 8:
        raise ModelError("The sample is too short for this ARIMA model.")
    t = np.arange(g, len(w))
    X = np.column_stack([np.ones(len(t))] + [w[t - i] for i in al] + [ee[t - i] for i in ml_])
    N = ["Constant"] + [f"AR, lag {i}" for i in al] + [f"MA, lag {i}" for i in ml_]
    sc = np.maximum(np.abs(X).max(0), 1e-12)
    a, c, out = trimmed(X / sc, w[t], o["h"], o["goal"], o["trim"], None if o["goal"] == "tan" else np.r_[(w - ee)[t].mean() - w[t].mean() * A_.sum() - ee[t].mean() * B__.sum() if m.trend else 0., A_[np.array(al, int) - 1], B__[np.array(ml_, int) - 1]] * sc)
    a, c = a / sc, c / sc
    # future: centre path of the differences, errors zero; the width of the level adds up
    W, E_, R = list(w), list(ee), []
    for h in range(H):
        r = np.r_[1., [W[-i] for i in al], [E_[-i] for i in ml_]]
        R.append(r)
        W.append(float(r @ a)), E_.append(0.)
    R = np.array(R)
    f, s_ = R @ a, np.abs(R) @ c
    dl = am.difpoly(dd, D_, s)
    psi = np.zeros(H)                                                          # how a change today moves later levels
    for h in range(H):
        psi[h] = 1. if h == 0 else sum(dl[i - 1] * psi[h - i] for i in range(1, min(h, len(dl)) + 1))
    lv, z = [], list(y)
    for h in range(H):
        lv.append(f[h] + sum(dl[i - 1] * z[-i] for i in range(1, len(dl) + 1)))
        z.append(lv[-1])
    lv = np.array(lv)
    wd = np.array([np.sqrt(sum((psi[h - i] * s_[i]) ** 2 for i in range(h + 1))) for h in range(H)])
    fw, ww = X @ a, np.abs(X) @ c
    base = y[k + g:] - w[t]
    fit = np.r_[np.full(k + g, np.nan), base + fw]
    tr = np.where(TAUS < .5, -1 + np.sqrt(2 * TAUS), 1 - np.sqrt(2 * (1 - TAUS)))
    pt = []
    if d.show:
        pad = lambda v: np.r_[np.full(k + g, np.nan), v]
        mb = np.clip(1 - np.abs(w[t] - fw) / np.maximum(ww, 1e-12), 0, 1)
        pt = [("table", possib(0, a, c, N), "Fuzzy coefficients", f"Model of the differences: {am.label((p, dd, q), (P, D_, Q), s)}."), ("band", pad(base + fw), pad(base + fw - ww), pad(base + fw + ww), "Band of possibility in the sample"),
              ("table", pd.DataFrame({"Item": ["Mean width of the band", "Mean membership of the cases", "Cases left out"], "Value": [2 * ww.mean(), mb.mean(), float(len(out))]}), "Quality of the band"),
              ("table", pd.DataFrame({"Periods ahead": range(1, H + 1), "Worst possible": lv - wd, "Centre": lv, "Best possible": lv + wd}), "Possible values", "Spreads of the changes are joined as independent parts when they add up to the level.")]
    return Fc(lv, fit=fit, q=lv[:, None] + wd[:, None] * tr[None], k=len(a), label=f"{am.label((p, dd, q), (P, D_, Q), s)} with fuzzy coefficients", parts=pt, state=keep)


# ==================================================================== networks on fuzzy sets
NET = {"mlp": "Multilayer perceptron", "lstm": "LSTM", "gru": "GRU", "elm": "Extreme learning machine", "svr": "Support vector regression", "rf": "Random forest", "gbm": "Gradient boosting"}


class Rec:
    """A small recurrent network on sequences of memberships."""

    def __init__(self, cell, p, units, epochs, seed):
        self.cell, self.p, self.units, self.epochs, self.seed = cell, p, units, epochs, seed

    def fit(self, X, Y):
        import torch
        from torch import nn
        torch.manual_seed(self.seed)
        Y = Y.reshape(len(X), -1)
        k = X.shape[1] // self.p
        self.net = nn.ModuleList([(nn.LSTM if self.cell == "lstm" else nn.GRU)(k, self.units, batch_first=True), nn.Linear(self.units, Y.shape[1])])
        A, T = torch.tensor(X.reshape(len(X), self.p, k)[:, ::-1].copy(), dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
        op = torch.optim.Adam(self.net.parameters(), 1e-2, weight_decay=1e-4)
        v = max(4, len(A) // 6)
        best, st, bad = np.inf, None, 0
        for _ in range(self.epochs):
            for i in torch.randperm(len(A) - v).split(32):
                op.zero_grad()
                ((self.net[1](self.net[0](A[i])[0][:, -1]) - T[i]) ** 2).mean().backward()
                op.step()
            with torch.no_grad():
                e = float(((self.net[1](self.net[0](A[-v:])[0][:, -1]) - T[-v:]) ** 2).mean())
            if e < best - 1e-7:
                best, st, bad = e, {a: b.clone() for a, b in self.net.state_dict().items()}, 0
            else:
                bad += 1
                if bad > 12:
                    break
        self.net.load_state_dict(st)
        return self

    def predict(self, X):
        import torch
        with torch.no_grad():
            return self.net[1](self.net[0](torch.tensor(X.reshape(len(X), self.p, -1)[:, ::-1].copy(), dtype=torch.float32))[0][:, -1]).numpy().astype(float)


class Net(Model):
    """The relations between the sets are learned by a network: numbers of the sets, or all memberships."""

    def __init__(self, st, o, d):
        super().__init__(st, o)
        self.p = self.m = int(o["p"])
        self.seed = d.seed

    def _x(self, Lg):
        S_ = self.S
        if self.o["inp"] == "idx":
            return S_.lab(Lg[:, :self.p]) / (S_.k - 1.)
        M = S_.mu(Lg[:, :self.p].ravel())
        return (M / M.sum(1, keepdims=True)).reshape(len(Lg), -1)

    def learn(self, z):
        S_, o, n, p = self.S, self.o, len(z), self.p
        X = self._x(np.column_stack([z[p - 1 - i:n - 1 - i] for i in range(p)]))
        if o["outp"] == "idx":
            Y = S_.lab(z[p:]) / (S_.k - 1.)
        elif o["outp"] == "mu":
            Y = S_.mu(z[p:])
            Y /= Y.sum(1, keepdims=True)
        else:
            self.a, self.b = z.mean(), z.std() or 1.
            Y = (z[p:] - self.a) / self.b
        L_, sd = o["net"], self.seed
        import warnings
        self.f = []
        for j in range(int(o["nets"]) if L_ in ("mlp", "elm", "lstm", "gru") else 1):
            if L_ in ("lstm", "gru"):
                m = Rec(L_, p, o["units"], o["epochs"], sd + j)
            elif L_ == "mlp":
                from sklearn.neural_network import MLPRegressor
                m = MLPRegressor(hidden_layer_sizes=(int(o["units"]),), activation="tanh", solver="lbfgs", alpha=1e-2, max_iter=max(100, o["epochs"] * 5), random_state=sd + j)
            elif L_ == "elm":
                r = np.random.default_rng(sd + j)
                m = _Elm(r, int(o["units"]) * 3)
            else:
                from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
                from sklearn.multioutput import MultiOutputRegressor
                from sklearn.svm import SVR
                m = {"svr": lambda: SVR(C=1., epsilon=.05), "rf": lambda: RandomForestRegressor(150, min_samples_leaf=3, random_state=sd), "gbm": lambda: GradientBoostingRegressor(n_estimators=100, max_depth=2, learning_rate=.08, random_state=sd)}[L_]()
                m = MultiOutputRegressor(m) if np.ndim(Y) == 2 and L_ != "rf" else m
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit(X, Y)
            self.f.append(m)

    def raw(self, Lg):
        X = self._x(Lg)
        U, i = np.unique(X, axis=0, return_inverse=True)
        return np.mean([np.asarray(m.predict(U), float).reshape(len(U), -1) for m in self.f], 0)[np.ravel(i)]

    def point(self, Lg, t):
        v, S_ = self.raw(Lg), self.S
        if self.o["outp"] == "mu":
            v = np.maximum(v, 0)
            q = v.sum(1)
            return np.where(q > 1e-9, v @ S_.c / np.where(q > 1e-9, q, 1), S_.c[S_.lab(Lg[:, 0])])
        if self.o["outp"] == "idx":
            return np.interp(v[:, 0] * (S_.k - 1), np.arange(S_.k), S_.c)
        return self.a + self.b * v[:, 0]

    def parts(self, z, w):
        g = np.linspace(self.S.e[0], self.S.e[-1], 200)
        A = np.repeat(g[:, None], self.m, 1)
        c = Groups(self.S, {"fire": "hard"}, "freq")
        c.learn(z)
        f = one(self, z)
        q = np.isfinite(f)
        fc_ = one(c, z)
        return [("curves", g, {NET[self.o["net"]]: self.point(A, 0), "Table of relations, by frequency": c.point(A, 0)}, "Relation learned by the network and by a table", "Next value", "Present value (and the same before it)"), ("table", pd.DataFrame({"Relations from": [NET[self.o["net"]], "Table, by frequency"], "One-step RMSE in the sample": [np.sqrt(np.mean((z - f)[q] ** 2)), np.sqrt(np.mean((z - fc_)[q] ** 2))]}), "Inside the sample", "On the scale of the sets. A network can fit the past too closely; compare in the test period.")]


class _Elm:
    def __init__(self, r, h):
        self.r, self.h = r, h

    def fit(self, X, Y):
        self.W, self.c = self.r.uniform(-1, 1, (X.shape[1], self.h)), self.r.uniform(-1, 1, self.h)
        G = np.tanh(X @ self.W + self.c)
        Y = np.asarray(Y, float).reshape(len(X), -1)
        self.y0 = Y.mean(0)
        self.b = np.linalg.solve(G.T @ G + .1 * np.eye(self.h), G.T @ (Y - self.y0))
        return self

    def predict(self, X):
        return self.y0 + np.tanh(X @ self.W + self.c) @ self.b


@fts("ftann", "Fuzzy time series with networks and learners", [S("net", "Learner", NET), I("p", "Order", 2, 1, 12), S("inp", "The learner sees", {"mu": "All memberships", "idx": "Numbers of the sets"}), S("outp", "The learner answers with", {"val": "The value", "mu": "Memberships of the next value", "idx": "The number of the next set"}), I("units", "Hidden units", 8, 1, 200), I("nets", "Networks to average", 3, 1, 20, quick=1, deep=7), I("epochs", "Rounds of learning", 80, 10, 1000, quick=40, deep=200, step=10)],
     "Huarng and Yu (2006); Yu and Huarng (2010); Aladag, Basaran, Egrioglu, Yolcu and Uslu (2009); Egrioglu, Aladag and Yolcu (2013)", "", "A network, an LSTM or trees take the place of the table of relations", "High orders, for which a table would be nearly empty.", "F(t) = N̂(F(t−1), …, F(t−p))", slow=1, minn=30, sens=("p", [1, 2, 4]), ksel=False)
def f_ann(y, H, d, o):
    return run(y, H, d, o, lambda s, o, w: Net(s, o, d), "Network")


# ==================================================================== hybrids
hb.hy("hyfuz", "Econometric model with fuzzy rules", ["autoarima", "ets", "theta", "hw", "arfima", "ucm", "prophet", "setar", "garch", "arimax", "tslm", "ar"], "anfis", "add", "Zhang (2003); Khashei, Hejazi and Bijari (2008); Pannu and Tripathi (2020)", "", "A model of econometrics for the regular part, fuzzy rules or fuzzy time series for the rest", "The usual fuzzy hybrids, such as ARIMA with ANFIS or ARIMA with fuzzy time series.")
hb.deco("hyfuzd", "Decompose, forecast with fuzzy rules, add", ["stl", "ceemdan", "eemd", "emd", "vmd", "ewt", "modwt", "ssa", "mstl", "classic", "hp", "two"], "Sadaei, Guimarães, da Silva, Lee and Eslami (2017); Wei (2016)", "", "Any decomposition with fuzzy learners, such as wavelets with ANFIS or CEEMDAN with fuzzy time series", "Series with movements at several speeds.")
