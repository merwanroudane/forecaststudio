"""Machine learning on lagged values: features, strategies for several periods ahead, search of the settings, explanation. About forty learners.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import warnings
import numpy as np
import pandas as pd
from numba import njit
from . import arima as am
from .base import ModelError
from .fc import B, F, Fc, I, L, S, TAUS, method, seastest

STRAT = {"rec": "Recursive: one step, fed with its own forecasts", "dir": "Direct: one model for each horizon", "hor": "One model with the horizon as a predictor", "dirrec": "Direct and recursive together (DirRec)", "mean": "Mean of recursive and direct"}
MODE = {"auto": "Chosen by tests", "lev": "The level", "dif": "The change from today", "sdif": "The change from the same season", "win": "The level divided by the mean of the window"}
SEARCH = {"no": "Default settings", "rand": "Random search", "tpe": "Bayesian optimisation (TPE)", "ga": "Genetic algorithm", "de": "Differential evolution", "pso": "Particle swarm", "gwo": "Grey wolf", "woa": "Whale optimisation", "ssa": "Sparrow search"}


# ==================================================================== features
class Feats:
    """Turns a series into a table. Every row uses only what was known at its date."""

    def __init__(self, z, d, H, lags=0, mode="auto", roll=True, cal=True, lx=0, trend=False):
        self.z, self.d, self.s, self.H, self.n = z, d, d.s, H, len(z)
        n, s = self.n, self.s
        sea = s > 1 and n > 3 * s
        if mode == "auto":
            strong = sea and seastest(np.diff(z), s) and am.nsdiffs(z, s)[0]
            mode = "sdif" if strong else "dif" if am.ndiffs(z)[0] else "lev"
        if mode == "sdif" and not sea:
            mode = "dif"
        self.mode = mode
        self.off = s if mode == "sdif" else 1 if mode == "dif" else 0
        self.p = lags or min(max(s if 1 < s <= 24 else 6, 4), max(2, n // 6))
        self.past = bool(getattr(d, "past", False)) and d.X is not None and d.X.shape[1] > 0
        lx = max(lx, 1) if self.past else lx
        self.roll, self.cal, self.lx, self.trend = roll and self.p >= 4, cal and sea, lx, trend
        self.sea = sea and self.p < s                                   # the same season of the last cycle, when the lags do not reach it
        self.m = max(self.p + self.off, s + self.off if self.sea else 0, lx + 1, 2)
        if n - self.m - 1 < 12:
            raise ModelError("The series is too short for these lags. Choose fewer lags.")
        self.X = np.vstack([d.X, d.Xf]) if d.X is not None and d.X.shape[1] else None
        self.names = [f"Lag {i + 1}" for i in range(self.p)] + (["Same season of the last cycle"] if self.sea else []) + (["Mean of the window", "Std. deviation of the window", "Smallest of the window", "Largest of the window", "Mean of the last three", "Slope of the window"] if self.roll else [])
        self.names += ([f"Season {i + 1}" for i in range(s)] if self.cal and s <= 12 else [f"Season, {f} {k}" for k in range(1, 4) for f in ("sin", "cos")] if self.cal else []) + (["Time"] if trend else [])
        if self.X is not None:
            self.names += ([] if self.past else [f"{v}, that period" for v in d.xn]) + [f"{v}, lag {i}" for i in range(1, lx + 1) for v in d.xn]

    def _w(self, z):
        """The series that supplies the lags: level, change or seasonal change."""
        return z if self.off == 0 else z[self.off:] - z[:-self.off]

    def rows(self, z, t, h):
        """Features known at the end of period t-1 (the last value is z[t-1]) for period t+h-1. t: array of dates."""
        w = self._w(z)
        i = t - self.off                                                # position in w of the first unknown value
        W = np.column_stack([w[i - 1 - k] for k in range(self.p)])
        sc = None
        if self.mode == "win":
            sc = np.abs(W).mean(1) + 1e-12
            W = W / sc[:, None]
        C = [W]
        if self.sea:
            j = i + h - 1 - self.s * int(np.ceil(h / self.s))
            v = w[np.maximum(j, 0)]
            C.append((v / sc if sc is not None else v)[:, None])
        if self.roll:
            k = np.arange(self.p) - (self.p - 1) / 2
            C.append(np.column_stack([W.mean(1), W.std(1), W.min(1), W.max(1), W[:, :3].mean(1), -(W @ k) / (k @ k)]))
        if self.cal:
            q = (t + h - 1) % self.s
            C.append((q[:, None] == np.arange(self.s)).astype(float) if self.s <= 12 else np.column_stack([f(2 * np.pi * k_ * q / self.s) for k_ in range(1, 4) for f in (np.sin, np.cos)]))
        if self.trend:
            C.append(((t + h - 1) / self.n)[:, None])
        if self.X is not None:
            if not self.past:
                C.append(self.X[t + h - 1])
            for l in range(1, self.lx + 1):
                C.append(self.X[t - l])
        return np.column_stack(C), sc

    def base(self, z, t, h, sc):
        """What is added to (or multiplies) the output to give the level at t+h-1."""
        if self.mode == "lev":
            return 0.
        if self.mode == "dif":
            return z[t - 1]
        if self.mode == "sdif":
            return z[t + h - 1 - self.s * int(np.ceil(h / self.s))]
        return sc

    def train(self, h):
        t = np.arange(self.m, self.n - h + 1)
        Q, sc = self.rows(self.z, t, h)
        b = self.base(self.z, t, h, sc)
        y = self.z[t + h - 1]
        return Q, y / b if self.mode == "win" else y - b, t, b

    def up(self, v, b):
        return v * b if self.mode == "win" else v + b


# ==================================================================== learners written here
@njit(cache=True)
def _hin(x, y, R, W, knots):
    """Best knot of a pair of hinges for one variable and one parent, against the current residual R."""
    best, bk = -1., 0.
    for k in knots:
        a = np.maximum(x - k, 0) * W
        b = np.maximum(k - x, 0) * W
        aa, bb = a @ a, b @ b
        g = 0.
        if aa > 1e-12:
            g += (a @ R) ** 2 / aa
        if bb > 1e-12:
            g += (b @ R) ** 2 / bb
        if g > best:
            best, bk = g, k
    return best, bk


class Mars:
    """Multivariate adaptive regression splines of Friedman (1991): forward pairs of hinges, backward by GCV."""

    def __init__(self, terms=21, degree=1, penalty=3., nk=12):
        self.terms, self.degree, self.penalty, self.nk = terms, degree, penalty, nk

    def fit(self, X, y):
        n, k = X.shape
        T = [[]]
        D = np.ones((n, 1))
        kn = [np.unique(np.quantile(X[:, j], np.linspace(.08, .92, self.nk))) for j in range(k)]
        while len(T) < self.terms:
            q, _ = np.linalg.qr(D)
            r = y - q @ (q.T @ y)
            best = (0, None)
            for a, par in enumerate(T):
                if len(par) >= self.degree:
                    continue
                for j in range(k):
                    if any(j == u[0] for u in par) or len(kn[j]) < 2:
                        continue
                    g, c = _hin(np.ascontiguousarray(X[:, j]), y, r, np.ascontiguousarray(D[:, a]), kn[j])
                    if g > best[0]:
                        best = (g, (a, j, c))
            if best[1] is None or best[0] < 1e-4 * (y - y.mean()) @ (y - y.mean()):
                break
            a, j, c = best[1]
            for sg in (1, -1):
                v = np.maximum(sg * (X[:, j] - c), 0) * D[:, a]
                if v @ v > 1e-12:
                    T.append(T[a] + [(j, c, sg)])
                    D = np.column_stack([D, v])
        gcv = lambda D: (lambda b: ((y - D @ b) ** 2).sum() / n / max(1 - (D.shape[1] + self.penalty * (D.shape[1] - 1) / 2) / n, .01) ** 2)(np.linalg.lstsq(D, y, rcond=None)[0])
        keep = list(range(len(T)))
        best = (gcv(D), keep[:])
        while len(keep) > 1:
            v = [(gcv(D[:, [i for i in keep if i != j]]), j) for j in keep[1:]]
            g, j = min(v)
            keep.remove(j)
            if g < best[0]:
                best = (g, keep[:])
        self.T = [T[i] for i in best[1]]
        self.b = np.linalg.lstsq(D[:, best[1]], y, rcond=None)[0]
        return self

    def _d(self, X):
        D = np.ones((len(X), len(self.T)))
        for i, t in enumerate(self.T):
            for j, c, sg in t:
                D[:, i] *= np.maximum(sg * (X[:, j] - c), 0)
        return D

    def predict(self, X):
        return self._d(X) @ self.b


class Elm:
    """Extreme learning machine: random hidden layer, ridge output; an average of several nets. direct: also the inputs enter the output (RVFL)."""

    def __init__(self, units=50, ridge=.1, act="tanh", nets=20, direct=False, seed=1):
        self.units, self.ridge, self.act, self.nets, self.direct, self.seed = units, ridge, act, nets, direct, seed

    def _h(self, X, W, b):
        a = X @ W + b
        H = {"tanh": np.tanh, "sig": lambda v: 1 / (1 + np.exp(-np.clip(v, -50, 50))), "relu": lambda v: np.maximum(v, 0), "rbf": lambda v: np.exp(-v ** 2), "sin": np.sin}[self.act](a)
        return np.column_stack([np.ones(len(X)), H] + ([X] if self.direct else []))

    def fit(self, X, y):
        r = np.random.default_rng(self.seed)
        self.N = []
        for _ in range(self.nets):
            W, b = r.normal(0, 1 / np.sqrt(X.shape[1]), (X.shape[1], self.units)), r.uniform(-1, 1, self.units)
            H = self._h(X, W, b)
            A = H.T @ H + self.ridge * len(X) / 100 * np.diag(np.r_[0, np.ones(H.shape[1] - 1)])
            self.N.append((W, b, np.linalg.solve(A + 1e-10 * np.eye(len(A)), H.T @ y)))
        return self

    def predict(self, X):
        return np.mean([self._h(X, W, b) @ v for W, b, v in self.N], 0)


class Rbf:
    """Radial basis network: centres by k-means, ridge output."""

    def __init__(self, units=20, width=1., ridge=.1, seed=1):
        self.units, self.width, self.ridge, self.seed = units, width, ridge, seed

    def _h(self, X):
        D = ((X[:, None] - self.C) ** 2).sum(-1)
        return np.column_stack([np.ones(len(X)), np.exp(-D / (2 * (self.width * self.g) ** 2))])

    def fit(self, X, y):
        from sklearn.cluster import KMeans
        k = min(self.units, len(X) // 3)
        self.C = KMeans(k, n_init=3, random_state=self.seed).fit(X).cluster_centers_
        d = np.sqrt(((self.C[:, None] - self.C) ** 2).sum(-1))
        self.g = np.median(d[d > 0]) if k > 1 else 1.
        H = self._h(X)
        self.b = np.linalg.solve(H.T @ H + self.ridge * len(X) / 100 * np.diag(np.r_[0, np.ones(k)]) + 1e-10 * np.eye(k + 1), H.T @ y)
        return self

    def predict(self, X):
        return self._h(X) @ self.b


class Grnn:
    """General regression neural network (Specht 1991): a kernel average with one width chosen by leaving one out."""

    def __init__(self, width=0.):
        self.width = width

    def fit(self, X, y):
        self.X, self.y = X, y
        D = ((X[:, None] - X) ** 2).sum(-1) if len(X) <= 3000 else None
        if self.width or D is None:
            self.h = self.width or np.sqrt(X.shape[1])
        else:
            np.fill_diagonal(D, np.inf)
            m = np.sqrt(np.median(D[np.isfinite(D)]))
            best = None
            for h in m * np.geomspace(.08, 2, 25):
                W = np.exp(-(D - D.min(1)[:, None]) / (2 * h * h))
                e = ((y - W @ y / W.sum(1)) ** 2).mean()
                if best is None or e < best[0]:
                    best = (e, h)
            self.h = best[1]
        return self

    def predict(self, X):
        D = ((X[:, None] - self.X) ** 2).sum(-1)
        W = np.exp(-(D - D.min(1)[:, None]) / (2 * self.h ** 2))
        return W @ self.y / W.sum(1)


class Esn:
    """Echo state network: a fixed random recurrent layer that reads the lags from the oldest to the newest; ridge output."""

    def __init__(self, units=100, rho=.9, leak=.5, ridge=.1, nets=8, p=6, seed=1):
        self.units, self.rho, self.leak, self.ridge, self.nets, self.p, self.seed = units, rho, leak, ridge, nets, p, seed

    def _h(self, X, Wi, W):
        S_ = np.zeros((len(X), self.units))
        for k in range(self.p - 1, -1, -1):
            S_ = (1 - self.leak) * S_ + self.leak * np.tanh(X[:, k:k + 1] @ Wi[None] + S_ @ W)
        return np.column_stack([np.ones(len(X)), S_, X])

    def fit(self, X, y):
        r = np.random.default_rng(self.seed)
        self.N = []
        for _ in range(self.nets):
            W = r.normal(0, 1, (self.units, self.units)) * (r.random((self.units, self.units)) < .1)
            W *= self.rho / max(np.abs(np.linalg.eigvals(W)).max(), 1e-9)
            Wi = r.uniform(-1, 1, self.units)
            H = self._h(X, Wi, W)
            A = H.T @ H + self.ridge * len(X) / 20 * np.diag(np.r_[0, np.ones(H.shape[1] - 1)])
            self.N.append((Wi, W, np.linalg.solve(A + 1e-10 * np.eye(len(A)), H.T @ y)))
        return self

    def predict(self, X):
        return np.mean([self._h(X, a, b) @ v for a, b, v in self.N], 0)


class Gmdh:
    """Group method of data handling (Ivakhnenko 1968): layers of quadratic functions of pairs, kept by their errors on held-out rows."""

    def __init__(self, layers=3, width=8, share=.3):
        self.layers, self.width, self.share = layers, width, share

    @staticmethod
    def _q(a, b):
        return np.column_stack([np.ones(len(a)), a, b, a * b, a * a, b * b])

    def fit(self, X, y):
        n = len(X)
        v = np.arange(n) >= int((1 - self.share) * n)
        Z = X
        self.net, last = [], np.inf
        for _ in range(self.layers):
            R = []
            k = Z.shape[1]
            for i in range(k):
                for j in range(i + 1, k):
                    Q = self._q(Z[:, i], Z[:, j])
                    b = np.linalg.lstsq(Q[~v].T @ Q[~v] + 1e-3 * np.eye(6), Q[~v].T @ y[~v], rcond=None)[0]
                    R.append((((y[v] - Q[v] @ b) ** 2).mean(), i, j))
            R.sort()
            if not R or R[0][0] >= last * .999:
                break
            last = R[0][0]
            lay = []
            for _, i, j in R[:self.width]:
                Q = self._q(Z[:, i], Z[:, j])
                lay.append((i, j, np.linalg.lstsq(Q.T @ Q + 1e-3 * np.eye(6), Q.T @ y, rcond=None)[0]))
            self.net.append(lay)
            Z = np.column_stack([self._q(Z[:, i], Z[:, j]) @ b for i, j, b in lay])
            lim = 5 * np.abs(y).max()
            Z = np.clip(Z, -lim, lim)
        if not self.net:
            Q = np.column_stack([np.ones(n), X])
            self.b0 = np.linalg.lstsq(Q.T @ Q + 1e-2 * np.eye(Q.shape[1]), Q.T @ y, rcond=None)[0]
        self.lim = 5 * np.abs(y).max()
        return self

    def predict(self, X):
        if not self.net:
            return np.column_stack([np.ones(len(X)), X]) @ self.b0
        Z = X
        for lay in self.net:
            Z = np.clip(np.column_stack([self._q(Z[:, i], Z[:, j]) @ b for i, j, b in lay]), -self.lim, self.lim)
        return Z[:, 0]


class Anfis:
    """Neuro-fuzzy rules of Takagi and Sugeno: fuzzy c-means for the premises, ridge lines for the conclusions."""

    def __init__(self, rules=4, fuzz=2., ridge=1., seed=1):
        self.rules, self.fuzz, self.ridge, self.seed = rules, fuzz, ridge, seed

    def _u(self, X):
        D = ((X[:, None] - self.C) ** 2).sum(-1) + 1e-9
        W = D ** (-1 / (self.fuzz - 1))
        return W / W.sum(1)[:, None]

    def fit(self, X, y):
        r = np.random.default_rng(self.seed)
        self.C = X[r.choice(len(X), self.rules, replace=False)]
        for _ in range(60):
            U = self._u(X) ** self.fuzz
            C = U.T @ X / U.sum(0)[:, None]
            if np.abs(C - self.C).max() < 1e-5:
                break
            self.C = C
        U = self._u(X)
        Q = np.column_stack([np.ones(len(X)), X])
        H = (U[:, :, None] * Q[:, None]).reshape(len(X), -1)
        R = np.tile(np.r_[1e-6, np.ones(X.shape[1])], self.rules)
        self.b = np.linalg.solve(H.T @ H + self.ridge * np.diag(R) * len(X) / 50, H.T @ y)
        return self

    def predict(self, X):
        Q = np.column_stack([np.ones(len(X)), X])
        return (self._u(X)[:, :, None] * Q[:, None]).reshape(len(X), -1) @ self.b


class ModelTree:
    """A tree with a ridge line in each leaf (idea of M5 and Cubist), smoothed with the line of the whole sample; optional committees."""

    def __init__(self, leaf=25, depth=4, ridge=1., smooth=15., trees=1, seed=1):
        self.leaf, self.depth, self.ridge, self.smooth, self.trees, self.seed = leaf, depth, ridge, smooth, trees, seed

    def _line(self, X, y):
        Q = np.column_stack([np.ones(len(X)), X])
        return np.linalg.solve(Q.T @ Q + self.ridge * np.diag(np.r_[1e-9, np.ones(X.shape[1])]), Q.T @ y)

    def fit(self, X, y):
        from sklearn.tree import DecisionTreeRegressor
        r = np.random.default_rng(self.seed)
        self.b0, self.T = self._line(X, y), []
        self.lo, self.hi = y.min() - np.ptp(y), y.max() + np.ptp(y)
        for q in range(self.trees):
            i = np.arange(len(X)) if self.trees == 1 else r.integers(0, len(X), len(X))
            t = DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=min(self.leaf, max(3, len(X) // 4)), max_features=None if self.trees == 1 else .5, random_state=q).fit(X[i], y[i])
            lf = t.apply(X[i])
            B_ = {}
            for l in np.unique(lf):
                j = i[lf == l]
                w = len(j) / (len(j) + self.smooth)
                B_[l] = w * self._line(X[j], y[j]) + (1 - w) * self.b0
            self.T.append((t, B_))
        return self

    def predict(self, X):
        Q = np.column_stack([np.ones(len(X)), X])
        P = [np.array([Q[i] @ B_[l] for i, l in enumerate(t.apply(X))]) for t, B_ in self.T]
        return np.clip(np.mean(P, 0), self.lo, self.hi)


class Ppr:
    """Projection pursuit regression (Friedman and Stuetzle 1981): smooth functions of a few directions."""

    def __init__(self, terms=3, knots=6, ridge=1., rounds=12, seed=1):
        self.terms, self.knots, self.ridge, self.rounds, self.seed = terms, knots, ridge, rounds, seed

    def _b(self, u, k):
        c = np.clip(u, k[0], k[-1])
        return np.column_stack([np.ones(len(u)), u, c ** 2] + [np.maximum(c - q, 0) ** 3 for q in k[1:-1]])

    def _db(self, u, k):
        c = np.clip(u, k[0], k[-1])
        i = (u > k[0]) & (u < k[-1])
        return np.column_stack([np.zeros(len(u)), np.ones(len(u)), 2 * c * i] + [3 * np.maximum(c - q, 0) ** 2 * i for q in k[1:-1]])

    def _sm(self, u, r):
        k = np.unique(np.quantile(u, np.linspace(.02, .98, self.knots)))
        Q = self._b(u, k)
        s = Q.std(0) + 1e-9
        s[0] = 1
        A = (Q / s).T @ (Q / s) + self.ridge * np.diag(np.r_[0, .1, np.ones(Q.shape[1] - 2)])
        return k, np.linalg.solve(A + 1e-9 * np.eye(len(A)), (Q / s).T @ r) / s

    def fit(self, X, y):
        self.m, self.T = y.mean(), []
        r = y - self.m
        for _ in range(self.terms):
            Q = np.column_stack([X])
            w = np.linalg.solve(Q.T @ Q + len(X) / 20 * np.eye(X.shape[1]), Q.T @ r) + np.random.default_rng(self.seed + len(self.T)).normal(0, .05, X.shape[1])
            w /= np.linalg.norm(w) + 1e-12
            best = None
            for _ in range(self.rounds):
                u = X @ w
                k, b = self._sm(u, r)
                f, g = self._b(u, k) @ b, self._db(u, k) @ b
                e = ((r - f) ** 2).sum()
                if best is None or e < best[0]:
                    best = (e, w.copy(), k, b)
                G = X * g[:, None]
                dw = np.linalg.solve(G.T @ G + (1e-3 * np.trace(G.T @ G) / X.shape[1] + 1e-9) * np.eye(X.shape[1]), G.T @ (r - f))
                w = w + dw
                w /= np.linalg.norm(w) + 1e-12
            _, w, k, b = best
            self.T.append((w, k, b))
            r = r - self._b(X @ w, k) @ b
        return self

    def predict(self, X):
        return self.m + sum(self._b(X @ w, k) @ b for w, k, b in self.T)


class NGB:
    """Natural gradient boosting of Duan et al. (2020) for a normal distribution: trees for the mean and for the log standard deviation."""

    def __init__(self, trees=300, rate=.03, depth=3, leaf=8, sub=.8, seed=1):
        self.trees, self.rate, self.depth, self.leaf, self.sub, self.seed = trees, rate, depth, leaf, sub, seed

    def fit(self, X, y):
        from sklearn.tree import DecisionTreeRegressor
        r = np.random.default_rng(self.seed)
        self.m0, self.l0 = y.mean(), np.log(y.std() + 1e-12)
        m, l = np.full(len(y), self.m0), np.full(len(y), self.l0)
        self.T = []
        for q in range(self.trees):
            i = r.random(len(y)) < self.sub
            s2 = np.exp(2 * l)
            gm, gl = m - y, .5 * (1 - (y - m) ** 2 / s2)
            a, b = (DecisionTreeRegressor(max_depth=self.depth, min_samples_leaf=self.leaf, random_state=q).fit(X[i], g[i]) for g in (gm, gl))
            pm, pl_ = a.predict(X), b.predict(X)
            nl = lambda c: np.mean(np.maximum(l - c * pl_, -12) + .5 * (y - m + c * pm) ** 2 * np.exp(-2 * np.maximum(l - c * pl_, -12)))
            c = min((1., .5, .25, 2.), key=nl)
            m, l = m - self.rate * c * pm, np.maximum(l - self.rate * c * pl_, self.l0 - 4)
            self.T.append((c, a, b))
        return self

    def dist(self, X):
        m, l = np.full(len(X), self.m0), np.full(len(X), self.l0)
        for c, a, b in self.T:
            m, l = m - self.rate * c * a.predict(X), np.maximum(l - self.rate * c * b.predict(X), self.l0 - 4)
        return m, np.exp(l)

    def predict(self, X):
        return self.dist(X)[0]


class Qrf:
    """Quantile regression forest of Meinshausen (2006): weights of the leaves on the outcomes."""

    def __init__(self, trees=300, leaf=5, feats=.5, seed=1, extra=False):
        self.trees, self.leaf, self.feats, self.seed, self.extra = trees, leaf, feats, seed, extra

    def fit(self, X, y):
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
        self.f = (ExtraTreesRegressor if self.extra else RandomForestRegressor)(self.trees, min_samples_leaf=self.leaf, max_features=self.feats, random_state=self.seed, bootstrap=True, oob_score=True, n_jobs=1).fit(X, y)
        self.y, self.lv = y, self.f.apply(X)
        self.oob_prediction_, self.feature_importances_ = self.f.oob_prediction_, self.f.feature_importances_
        return self

    def predict(self, X):
        return self.f.predict(X)

    def quant(self, X, taus):
        P = self.f.apply(X)
        o = np.argsort(self.y)
        ys = self.y[o]
        R = []
        for r in P:
            M = self.lv == r
            w = (M / np.maximum(M.sum(0), 1)).mean(1)[o]
            c = np.cumsum(w)
            R.append(np.interp(taus, c / c[-1] - w / 2 / c[-1], ys))
        return np.array(R)


class Boost2:
    """Componentwise L2 boosting of Bühlmann and Yu (2003), stopped by a corrected AIC."""

    def __init__(self, steps=500, rate=.1):
        self.steps, self.rate = steps, rate

    def fit(self, X, y):
        n, k = X.shape
        self.m = y.mean()
        r, b = y - self.m, np.zeros(k)
        d = (X ** 2).sum(0) + 1e-12
        Bh = np.zeros((n, n)) if n <= 600 else None
        best, tr = (np.inf, b.copy()), 0.
        for _ in range(self.steps):
            g = X.T @ r
            j = int(np.argmax(g ** 2 / d))
            c = self.rate * g[j] / d[j]
            b[j] += c
            r = r - c * X[:, j]
            if Bh is not None:
                Bh += self.rate / d[j] * np.outer(X[:, j], X[:, j] - X[:, j] @ Bh)
                tr = np.trace(Bh)
            else:
                tr += self.rate * (1 - tr / n)
            if tr + 2 >= n:
                break
            v = np.log(r @ r / n) + (1 + tr / n) / (1 - (tr + 2) / n)
            if v < best[0]:
                best = (v, b.copy())
        self.coef_ = best[1]
        return self

    def predict(self, X):
        return self.m + X @ self.coef_


class Subset:
    """Complete subset regressions of Elliott, Gargano and Timmermann (2013): the mean of many regressions with k predictors each."""

    def __init__(self, k=4, models=400, seed=1):
        self.k, self.models, self.seed = k, models, seed

    def fit(self, X, y):
        from itertools import combinations
        from math import comb
        K = X.shape[1]
        k = min(self.k, K)
        r = np.random.default_rng(self.seed)
        C = list(combinations(range(K), k)) if comb(K, k) <= self.models else [r.choice(K, k, replace=False) for _ in range(self.models)]
        self.m, self.coef_ = y.mean(), np.zeros(K)
        A, g = X.T @ X + 1e-8 * np.eye(K), X.T @ (y - self.m)
        for c in C:
            c = list(c)
            self.coef_[c] += np.linalg.solve(A[np.ix_(c, c)], g[c]) / len(C)
        return self

    def predict(self, X):
        return self.m + X @ self.coef_


class Adaptive:
    """Adaptive lasso of Zou (2006): weights from a ridge regression."""

    def __init__(self, power=1.):
        self.power = power

    def fit(self, X, y):
        from sklearn.linear_model import LassoCV, RidgeCV
        from sklearn.model_selection import TimeSeriesSplit
        w = np.abs(RidgeCV(np.geomspace(1e-3, 1e4, 30)).fit(X, y).coef_) ** self.power + 1e-9
        m = LassoCV(cv=TimeSeriesSplit(4), max_iter=20000).fit(X * w, y)
        self.coef_, self.i = m.coef_ * w, m.intercept_
        return self

    def predict(self, X):
        return self.i + X @ self.coef_


@njit(cache=True)
def _lm(nn, ss, s2, t2):
    return .5 * np.log(s2 / (s2 + nn * t2)) + .5 * t2 * ss * ss / (s2 * (s2 + nn * t2))


@njit(cache=True)
def _bart(X, y, m, burn, keep, k, nu, lam, al, be, minn, seed, Xn):
    """Bayesian additive regression trees with stumps grown and pruned (Chipman, George and McCulloch 2010). Depth up to 4."""
    np.random.seed(seed)
    n, p = X.shape
    M = 31
    var = np.full((m, M), -1)
    cut = np.zeros((m, M))
    mu = np.zeros((m, M))
    node = np.zeros((m, n), np.int64)
    F_ = np.zeros((m, n))
    s2 = y.var()
    sm = .5 / (k * np.sqrt(m)) * (y.max() - y.min())
    t2 = sm * sm
    out, sg = np.empty((keep, len(Xn))), np.empty(keep)
    cnt = np.zeros(p)
    fs = F_.sum(0)
    for it in range(burn + keep):
        for j in range(m):
            r = y - fs + F_[j]
            isl, inn = [q for q in range(0)], [q for q in range(0)]
            st = [0]
            while len(st):
                q = st.pop()
                if var[j, q] < 0:
                    isl.append(q)
                else:
                    inn.append(q)
                    st.append(2 * q + 1)
                    st.append(2 * q + 2)
            grow = len(inn) == 0 or np.random.random() < .5
            if grow:
                q = isl[np.random.randint(len(isl))]
                if q < 15:
                    ix = np.flatnonzero(node[j] == q)
                    v = np.random.randint(p)
                    if len(ix) >= 2 * minn:
                        c = X[ix[np.random.randint(len(ix))], v]
                        nl = 0
                        sl = 0.
                        sa = 0.
                        for i in ix:
                            sa += r[i]
                            if X[i, v] <= c:
                                nl += 1
                                sl += r[i]
                        nr = len(ix) - nl
                        if nl >= minn and nr >= minn:
                            dep = int(np.log2(q + 1))
                            ps, pc = al * (1 + dep) ** (-be), al * (2 + dep) ** (-be)
                            a = _lm(nl, sl, s2, t2) + _lm(nr, sa - sl, s2, t2) - _lm(len(ix), sa, s2, t2) + np.log(ps) + 2 * np.log(1 - pc) - np.log(1 - ps)
                            par = (q - 1) // 2
                            sib = q + 1 if q % 2 else q - 1
                            nog = 1
                            for u in inn:
                                if var[j, 2 * u + 1] < 0 and var[j, 2 * u + 2] < 0 and not (q > 0 and u == par and var[j, sib] < 0):
                                    nog += 1
                            a += np.log(len(isl) / nog) + (np.log(.5) if len(inn) == 0 else 0.)
                            if np.log(np.random.random()) < a:
                                var[j, q], cut[j, q] = v, c
                                var[j, 2 * q + 1] = var[j, 2 * q + 2] = -1
                                for i in ix:
                                    node[j, i] = 2 * q + 1 if X[i, v] <= c else 2 * q + 2
            else:
                L_ = [u for u in inn if var[j, 2 * u + 1] < 0 and var[j, 2 * u + 2] < 0]
                q = L_[np.random.randint(len(L_))]
                nl = nr = 0
                sl = sr = 0.
                for i in range(n):
                    if node[j, i] == 2 * q + 1:
                        nl += 1
                        sl += r[i]
                    elif node[j, i] == 2 * q + 2:
                        nr += 1
                        sr += r[i]
                dep = int(np.log2(q + 1))
                ps, pc = al * (1 + dep) ** (-be), al * (2 + dep) ** (-be)
                a = _lm(nl + nr, sl + sr, s2, t2) - _lm(nl, sl, s2, t2) - _lm(nr, sr, s2, t2) + np.log(1 - ps) - np.log(ps) - 2 * np.log(1 - pc)
                a += np.log(len(L_) / (len(isl) - 1)) - (np.log(.5) if len(inn) == 1 else 0.)
                if np.log(np.random.random()) < a:
                    var[j, q] = -1
                    for i in range(n):
                        if node[j, i] == 2 * q + 1 or node[j, i] == 2 * q + 2:
                            node[j, i] = q
            S_, N_ = np.zeros(M), np.zeros(M)
            for i in range(n):
                S_[node[j, i]] += r[i]
                N_[node[j, i]] += 1
            for q in range(M):
                if N_[q]:
                    V = 1 / (N_[q] / s2 + 1 / t2)
                    mu[j, q] = V * S_[q] / s2 + np.sqrt(V) * np.random.standard_normal()
            for i in range(n):
                f = mu[j, node[j, i]]
                fs[i] += f - F_[j, i]
                F_[j, i] = f
        e = y - fs
        s2 = (nu * lam + e @ e) / (2 * np.random.gamma((nu + n) / 2, 1.))
        if it >= burn:
            sg[it - burn] = np.sqrt(s2)
            for i in range(len(Xn)):
                f = 0.
                for j in range(m):
                    q = 0
                    while var[j, q] >= 0:
                        q = 2 * q + 1 if Xn[i, var[j, q]] <= cut[j, q] else 2 * q + 2
                    f += mu[j, q]
                out[it - burn, i] = f
            for j in range(m):
                for q in range(15):
                    if var[j, q] >= 0:
                        a = q
                        ok = True
                        while a > 0:
                            a = (a - 1) // 2
                            ok = ok and var[j, a] >= 0
                        if ok:
                            cnt[var[j, q]] += 1
    return out, sg, cnt


class Bart:
    def __init__(self, trees=50, burn=300, keep=500, k=2., seed=1):
        self.trees, self.burn, self.keep, self.k, self.seed = trees, burn, keep, k, seed

    def fit(self, X, y):
        self.X, self.y, self.m = X, y - y.mean(), y.mean()
        b = np.linalg.lstsq(np.column_stack([np.ones(len(X)), X]).T @ np.column_stack([np.ones(len(X)), X]) + 1e-3 * np.eye(X.shape[1] + 1), np.column_stack([np.ones(len(X)), X]).T @ y, rcond=None)[0]
        self.s = min((y - np.column_stack([np.ones(len(X)), X]) @ b).std(), y.std())
        return self

    def draws(self, Xn):
        from scipy.stats import chi2
        o, s, c = _bart(self.X, self.y, self.trees, self.burn, self.keep, self.k, 3., self.s ** 2 * chi2.ppf(.1, 3) / 3, .95, 2., 5, self.seed, np.ascontiguousarray(Xn))
        self.feature_importances_ = c / max(c.sum(), 1)
        return o + self.m, s

    def predict(self, X):
        return self.draws(X)[0].mean(0)


class RuleFit:
    """Rules of small boosted trees, chosen by the lasso together with the linear terms (Friedman and Popescu 2008)."""

    def __init__(self, trees=60, depth=3, seed=1):
        self.trees, self.depth, self.seed = trees, depth, seed

    def _r(self, X):
        P = np.column_stack([t[0].decision_path(X).toarray()[:, 1:] for t in self.g.estimators_])[:, self.k]
        return np.column_stack([P / self.sd, .4 * np.clip(X, self.lo, self.hi)])

    def fit(self, X, y):
        from sklearn.ensemble import GradientBoostingRegressor
        from sklearn.linear_model import LassoCV
        from sklearn.model_selection import TimeSeriesSplit
        self.lo, self.hi = np.quantile(X, [.025, .975], axis=0)
        self.g = GradientBoostingRegressor(n_estimators=self.trees, max_depth=self.depth, learning_rate=.05, subsample=.6, min_samples_leaf=max(5, len(X) // 25), random_state=self.seed).fit(X, y)
        P = np.column_stack([t[0].decision_path(X).toarray()[:, 1:] for t in self.g.estimators_])
        self.k = np.flatnonzero((P.mean(0) > .02) & (P.mean(0) < .98))
        self.sd = P[:, self.k].std(0) + 1e-9
        self.m = LassoCV(cv=TimeSeriesSplit(4), max_iter=5000, n_alphas=40).fit(self._r(X), y)
        return self

    def predict(self, X):
        return self.m.predict(self._r(X))


# ==================================================================== registry of learners
def _sk(path, **k):
    import importlib
    m, c = path.rsplit(".", 1)
    return getattr(importlib.import_module(m), c)(**k)


def _cv():
    from sklearn.model_selection import TimeSeriesSplit
    return TimeSeriesSplit(4)


GR = np.geomspace(1e-3, 1e4, 40)
# key: (builder(option values, seed, features), space of the search: option -> (low, high, scale))
LEARN = {
    "ridge": (lambda o, r, f: _sk("sklearn.linear_model.RidgeCV", alphas=GR), {}),
    "lasso": (lambda o, r, f: Adaptive() if o["kind"] == "ada" else _sk("sklearn.linear_model.LassoCV", cv=_cv(), max_iter=20000) if o["kind"] == "lasso" else _sk("sklearn.linear_model.ElasticNetCV", cv=_cv(), l1_ratio=[.1, .3, .5, .7, .9, .95], max_iter=20000) if o["kind"] == "enet" else _sk("sklearn.linear_model.LassoLarsIC", criterion=o["kind"]), {}),
    "bayesreg": (lambda o, r, f: _sk("sklearn.linear_model." + ("BayesianRidge" if o["kind"] == "br" else "ARDRegression")), {}),
    "robreg": (lambda o, r, f: _sk("sklearn.linear_model.HuberRegressor", epsilon=o["eps"], alpha=o["alpha"], max_iter=2000) if o["kind"] == "huber" else _sk("sklearn.linear_model.QuantileRegressor", quantile=.5, alpha=o["alpha"] / 100, solver="highs") if o["kind"] == "lad" else _sk("sklearn.linear_model.RANSACRegressor", random_state=r) if o["kind"] == "ransac" else _sk("sklearn.linear_model.TheilSenRegressor", random_state=r, max_subpopulation=2000, n_jobs=1), {"alpha": (1e-5, 10, "log")}),
    "l2boost": (lambda o, r, f: Boost2(o["steps"], o["rate"]), {"rate": (.01, .5, "log")}),
    "csr": (lambda o, r, f: Subset(o["k"], o["models"], r), {"k": (1, 10, "int")}),
    "plsr": (lambda o, r, f: _Pls(o["k"], o["kind"]), {"k": (1, 8, "int")}),
    "knn": (lambda o, r, f: _Knn(o["k"], o["w"], o["met"], f.p, o["local"]), {"k": (1, 40, "log")}),
    "svr": (lambda o, r, f: _sk("sklearn.svm.NuSVR", kernel=o["ker"], C=o["C"], nu=o["nu"], gamma=o["gamma"] or "scale", degree=o["deg"], max_iter=200000) if o["kind"] == "nu" else _sk("sklearn.svm.SVR", kernel=o["ker"], C=o["C"], epsilon=o["eps"], gamma=o["gamma"] or "scale", degree=o["deg"], max_iter=200000) if o["kind"] == "eps" else _Ls(o["ker"], o["C"], o["gamma"], o["deg"]), {"C": (.01, 1000, "log"), "gamma": (1e-4, 1, "log"), "eps": (.001, .5, "log")}),
    "gpr": (lambda o, r, f: _Gp(o["ker"], o["n"], r), {}),
    "tree": (lambda o, r, f: _sk("sklearn.tree.DecisionTreeRegressor", max_depth=o["depth"] or None, min_samples_leaf=o["leaf"], ccp_alpha=o["prune"], random_state=r), {"depth": (2, 12, "int"), "leaf": (2, 40, "log")}),
    "mtree": (lambda o, r, f: ModelTree(o["leaf"], o["depth"], o["ridge"], 15., o["trees"], r), {"leaf": (8, 80, "log"), "depth": (1, 6, "int"), "ridge": (.01, 100, "log")}),
    "bagging": (lambda o, r, f: _sk("sklearn.ensemble.BaggingRegressor", estimator={"tree": lambda: _sk("sklearn.tree.DecisionTreeRegressor", min_samples_leaf=3), "ridge": lambda: _sk("sklearn.linear_model.RidgeCV", alphas=GR), "knn": lambda: _sk("sklearn.neighbors.KNeighborsRegressor", n_neighbors=5), "svr": lambda: _sk("sklearn.svm.SVR")}[o["base"]](), n_estimators=o["trees"], max_features=o["mf"], random_state=r, n_jobs=1, oob_score=True), {"mf": (.2, 1, "lin")}),
    "rf": (lambda o, r, f: Qrf(o["trees"], o["leaf"], o["mf"], r), {"leaf": (1, 30, "log"), "mf": (.1, 1, "lin")}),
    "extra": (lambda o, r, f: Qrf(o["trees"], o["leaf"], o["mf"], r, True), {"leaf": (1, 30, "log"), "mf": (.1, 1, "lin")}),
    "ada": (lambda o, r, f: _sk("sklearn.ensemble.AdaBoostRegressor", estimator=_sk("sklearn.tree.DecisionTreeRegressor", max_depth=o["depth"]), n_estimators=o["trees"], learning_rate=o["rate"], loss=o["loss"], random_state=r), {"depth": (1, 8, "int"), "rate": (.01, 1, "log")}),
    "gbm": (lambda o, r, f: _sk("sklearn.ensemble.GradientBoostingRegressor", n_estimators=o["trees"], learning_rate=o["rate"], max_depth=o["depth"], subsample=o["sub"], min_samples_leaf=o["leaf"], loss=o["loss"], random_state=r), {"rate": (.005, .3, "log"), "depth": (1, 8, "int"), "sub": (.4, 1, "lin"), "leaf": (1, 30, "log")}),
    "hgb": (lambda o, r, f: _sk("sklearn.ensemble.HistGradientBoostingRegressor", max_iter=o["trees"], learning_rate=o["rate"], max_depth=o["depth"] or None, min_samples_leaf=o["leaf"], l2_regularization=o["l2"], early_stopping=False, random_state=r), {"rate": (.005, .3, "log"), "leaf": (3, 60, "log"), "l2": (1e-4, 50, "log")}),
    "xgb": (lambda o, r, f: _Clip(_sk("xgboost.XGBRegressor", booster=o["boost"], n_estimators=o["trees"], learning_rate=o["rate"], max_depth=o["depth"], subsample=o["sub"], colsample_bytree=o["col"], reg_lambda=o["l2"], reg_alpha=o["l1"], min_child_weight=o["leaf"], objective=o["loss"], random_state=r, n_jobs=1, verbosity=0) if o["boost"] != "gblinear" else _sk("xgboost.XGBRegressor", booster="gblinear", n_estimators=o["trees"], learning_rate=min(o["rate"] * 5, .5), reg_lambda=o["l2"] / 1000, reg_alpha=o["l1"] / 1000, random_state=r, n_jobs=1, verbosity=0)), {"rate": (.005, .3, "log"), "depth": (1, 9, "int"), "sub": (.4, 1, "lin"), "col": (.3, 1, "lin"), "l2": (.01, 50, "log"), "leaf": (1, 20, "log")}),
    "lgbm": (lambda o, r, f: _sk("lightgbm.LGBMRegressor", boosting_type=o["boost"], n_estimators=o["trees"], learning_rate=o["rate"], num_leaves=o["leaves"], min_child_samples=o["leaf"], subsample=o["sub"], subsample_freq=1 if o["sub"] < 1 or o["boost"] == "rf" else 0, colsample_bytree=o["col"], reg_lambda=o["l2"], linear_tree=o["lin"], objective=o["loss"], random_state=r, n_jobs=1, verbosity=-1, deterministic=True, force_row_wise=True), {"rate": (.005, .3, "log"), "leaves": (3, 63, "log"), "leaf": (3, 60, "log"), "sub": (.4, .99, "lin"), "col": (.3, 1, "lin"), "l2": (1e-3, 50, "log")}),
    "cat": (lambda o, r, f: _sk("catboost.CatBoostRegressor", iterations=o["trees"], learning_rate=o["rate"], depth=o["depth"], l2_leaf_reg=o["l2"], boosting_type=o["boost"], random_seed=r, thread_count=1, verbose=False, allow_writing_files=False), {"rate": (.005, .3, "log"), "depth": (2, 8, "int"), "l2": (.5, 30, "log")}),
    "ngb": (lambda o, r, f: NGB(o["trees"], o["rate"], o["depth"], o["leaf"], .8, r), {"rate": (.005, .1, "log"), "depth": (1, 5, "int")}),
    "bart": (lambda o, r, f: Bart(o["trees"], o["burn"], o["keep"], o["k"], r), {}),
    "mars": (lambda o, r, f: Mars(o["terms"], o["degree"], o["pen"]), {"terms": (5, 41, "int"), "pen": (1, 6, "lin")}),
    "gamml": (lambda o, r, f: _Gam(o["knots"], o["inter"]), {"knots": (3, 10, "int")}),
    "ppr": (lambda o, r, f: Ppr(o["terms"], o["knots"], o["ridge"], 12, r), {"terms": (1, 6, "int"), "ridge": (.01, 100, "log")}),
    "rulefit": (lambda o, r, f: RuleFit(o["trees"], o["depth"], r), {"depth": (2, 5, "int")}),
    "elm": (lambda o, r, f: Elm(o["units"], o["ridge"], o["act"], o["nets"], o["kind"] == "rvfl", r) if o["kind"] != "ker" else _Ls("rbf", 100 / o["ridge"], 0., 3), {"units": (5, 200, "log"), "ridge": (1e-4, 100, "log")}),
    "rbfnet": (lambda o, r, f: Rbf(o["units"], o["width"], o["ridge"], r) if o["kind"] == "rbf" else Grnn(), {"units": (4, 60, "log"), "width": (.3, 4, "log"), "ridge": (1e-4, 10, "log")}),
    "esn": (lambda o, r, f: Esn(o["units"], o["rho"], o["leak"], o["ridge"], o["nets"], f.p, r), {"units": (20, 300, "log"), "rho": (.1, 1.3, "lin"), "leak": (.1, 1, "lin"), "ridge": (1e-4, 100, "log")}),
    "gmdh": (lambda o, r, f: Gmdh(o["layers"], o["width"]), {"layers": (1, 5, "int"), "width": (3, 15, "int")}),
    "anfis": (lambda o, r, f: Anfis(o["rules"], o["fuzz"], o["ridge"], r), {"rules": (2, 8, "int"), "ridge": (.01, 100, "log")}),
    "gplearn": (lambda o, r, f: _sk("gplearn.genetic.SymbolicRegressor", population_size=o["pop"], generations=o["gen"], parsimony_coefficient=o["pars"], function_set=("add", "sub", "mul", "div", "sin", "abs", "max", "min"), random_state=r, n_jobs=1), {}),
    "nnar": (lambda o, r, f: _Mlp(o["units"], o["layers"], o["act"], o["alpha"], o["nets"], o["solver"], r), {"units": (2, 64, "log"), "alpha": (1e-5, 10, "log")}),
}


class _Clip:
    """Keeps xgboost quiet about missing values."""
    def __init__(self, m):
        self.m = m

    def fit(self, X, y):
        self.m.fit(X, y)
        self.feature_importances_ = getattr(self.m, "feature_importances_", None) if self.m.get_params()["booster"] != "gblinear" else None
        return self

    def predict(self, X):
        return self.m.predict(X).astype(float)


class _Pls:
    def __init__(self, k, kind):
        self.k, self.kind = k, kind

    def fit(self, X, y):
        k = min(self.k, X.shape[1])
        if self.kind == "pls":
            from sklearn.cross_decomposition import PLSRegression
            self.m = PLSRegression(k).fit(X, y)
            self.coef_ = self.m.coef_.ravel()
            return self
        self.mu, w = y.mean(), np.ones(X.shape[1])
        if self.kind == "spca":                                          # scaled PCA of Huang et al. (2022)
            w = np.abs(X.T @ (y - self.mu) / (X ** 2).sum(0))
        _, _, V = np.linalg.svd(X * w, full_matrices=False)
        Z = X * w @ V[:k].T
        self.coef_ = w * (V[:k].T @ np.linalg.lstsq(Z, y - self.mu, rcond=None)[0])
        self.m = None
        return self

    def predict(self, X):
        return self.m.predict(X).ravel() if self.m is not None else self.mu + X @ self.coef_


class _Knn:
    """Nearest neighbours: the past that looks most like today."""

    def __init__(self, k, w, met, p, local):
        self.k, self.w, self.met, self.p, self.local = k, w, met, p, local

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def _d(self, X):
        if self.met == "dtw":
            return _dtwall(np.ascontiguousarray(X[:, :self.p]), np.ascontiguousarray(self.X[:, :self.p]), max(1, self.p // 5))
        D = X[:, None] - self.X
        return np.abs(D).sum(-1) if self.met == "l1" else np.sqrt((D ** 2).sum(-1))

    def predict(self, X, loo=False):
        D = self._d(X)
        k = min(self.k or max(3, int(np.sqrt(len(self.y)))), len(self.y) - 1)
        o = np.argsort(D, 1)[:, :k]
        d = np.take_along_axis(D, o, 1)
        W = np.ones_like(d) if self.w == "u" else 1 / (d + 1e-9 * D.max() + 1e-12) if self.w == "d" else np.exp(-.5 * (d / (d[:, -1:] / 2 + 1e-12)) ** 2)
        if not self.local:
            return (W * self.y[o]).sum(1) / W.sum(1)
        R = np.empty(len(X))
        for i in range(len(X)):                                           # local linear map
            Q = np.column_stack([np.ones(k), self.X[o[i]] - X[i]])
            A = Q.T @ (Q * W[i][:, None])
            R[i] = np.linalg.solve(A + np.diag(np.r_[1e-9, np.full(Q.shape[1] - 1, .1 * np.trace(A) / len(A) + 1e-9)]), Q.T @ (W[i] * self.y[o[i]]))[0]
        return R


@njit(cache=True)
def _dtwall(A, B, w):
    n, m, p = len(A), len(B), A.shape[1]
    D = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            c = np.full((p + 1, p + 1), np.inf)
            c[0, 0] = 0
            for a in range(1, p + 1):
                for b in range(max(1, a - w), min(p, a + w) + 1):
                    c[a, b] = (A[i, a - 1] - B[j, b - 1]) ** 2 + min(c[a - 1, b], c[a, b - 1], c[a - 1, b - 1])
            D[i, j] = np.sqrt(c[p, p])
    return D


class _Ls:
    """Least squares support vector machine: kernel ridge with a constant."""

    def __init__(self, ker, C, gamma, deg):
        self.ker, self.C, self.gamma, self.deg = ker, C, gamma, deg

    def _k(self, A, B_):
        g = self.gamma or 1 / A.shape[1]
        if self.ker == "linear":
            return A @ B_.T
        if self.ker == "poly":
            return (g * A @ B_.T + 1) ** self.deg
        if self.ker == "sigmoid":
            return np.tanh(g * A @ B_.T)
        return np.exp(-g * np.maximum((A ** 2).sum(1)[:, None] + (B_ ** 2).sum(1) - 2 * A @ B_.T, 0))

    def fit(self, X, y):
        n = len(X)
        A = np.zeros((n + 1, n + 1))
        A[0, 1:] = A[1:, 0] = 1
        A[1:, 1:] = self._k(X, X) + np.eye(n) / self.C
        s = np.linalg.lstsq(A, np.r_[0, y], rcond=None)[0] if self.ker == "sigmoid" else np.linalg.solve(A, np.r_[0, y])
        self.b, self.a, self.X = s[0], s[1:], X
        return self

    def predict(self, X):
        return self._k(X, self.X) @ self.a + self.b


class _Gp:
    def __init__(self, ker, top, seed):
        self.ker, self.top, self.seed = ker, top, seed

    def fit(self, X, y):
        from sklearn.gaussian_process import GaussianProcessRegressor, kernels as K
        X, y = X[-self.top:], y[-self.top:]
        l = np.sqrt(X.shape[1])
        k = {"rbf": lambda: K.RBF(l, (1e-1, 1e4)), "m32": lambda: K.Matern(l, (1e-1, 1e4), 1.5), "m52": lambda: K.Matern(l, (1e-1, 1e4), 2.5), "rq": lambda: K.RationalQuadratic(l, 1., (1e-1, 1e4), (1e-2, 1e3)), "lin": lambda: K.DotProduct(1., (1e-3, 1e3)), "sum": lambda: K.ConstantKernel(1., (1e-3, 1e3)) * K.DotProduct(1., (1e-3, 1e3)) + K.ConstantKernel(1., (1e-3, 1e3)) * K.Matern(l, (1e-1, 1e4), 2.5), "ard": lambda: K.RBF(np.full(X.shape[1], l), (1e-1, 1e5))}[self.ker]()
        self.m = y.mean()
        self.g = GaussianProcessRegressor(K.ConstantKernel(1., (1e-3, 1e3)) * k + K.WhiteKernel(.3, (1e-5, 1e1)), alpha=1e-8, n_restarts_optimizer=0, random_state=self.seed).fit(X, y - self.m)
        return self

    def predict(self, X):
        return self.g.predict(X) + self.m

    def dist(self, X):
        a, s = self.g.predict(X, return_std=True)
        return a + self.m, s


class _Gam:
    def __init__(self, knots, inter):
        self.knots, self.inter = knots, inter

    def fit(self, X, y):
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
        self.i = np.flatnonzero([len(np.unique(c)) > 8 for c in X.T])
        self.j = np.setdiff1d(np.arange(X.shape[1]), self.i)
        self.t = make_pipeline(SplineTransformer(self.knots, degree=3, knots="quantile", extrapolation="linear", include_bias=False), StandardScaler()).fit(X[:, self.i]) if len(self.i) else None
        self.q = PolynomialFeatures(2, interaction_only=True, include_bias=False).fit(X[:, self.i[:6]]) if self.inter and len(self.i) else None
        self.m = RidgeCV(np.geomspace(1e-2, 1e5, 40)).fit(self._z(X), y)
        return self

    def _z(self, X):
        return np.column_stack([X[:, self.j]] + ([self.t.transform(X[:, self.i])] if self.t is not None else []) + ([self.q.transform(X[:, self.i[:6]])] if self.q is not None else []))

    def predict(self, X):
        return self.m.predict(self._z(X))


class _Mlp:
    """Average of several small networks (as nnetar of the forecast package)."""

    def __init__(self, units, layers, act, alpha, nets, solver, seed):
        self.a = (units, layers, act, alpha, nets, solver, seed)

    def fit(self, X, y):
        from sklearn.neural_network import MLPRegressor
        u, l, act, al, nets, sv, seed = self.a
        u = u or max(2, X.shape[1] // 2 + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.N = [MLPRegressor(hidden_layer_sizes=(u,) * l, activation=act, alpha=al, solver=sv, max_iter=400 if sv == "lbfgs" else 600, early_stopping=sv == "adam" and len(X) > 100, learning_rate_init=.005, random_state=seed + i).fit(X, y) for i in range(nets)]
        return self

    def predict(self, X):
        return np.median([m.predict(X) for m in self.N], 0)


# ==================================================================== search of the settings
def _dec(u, sp):
    """A point of the unit cube to settings."""
    o = {}
    for x, (k, (a, b, how)) in zip(np.clip(u, 0, 1), sp.items()):
        if how == "log":
            v = float(np.exp(np.log(a) + x * (np.log(b) - np.log(a))))
            o[k] = int(round(v)) if isinstance(a, int) and isinstance(b, int) and b > 8 and a >= 1 and k in ("k", "leaf", "leaves", "units") else v
        elif how == "int":
            o[k] = int(round(a + x * (b - a)))
        else:
            o[k] = float(a + x * (b - a))
    return o


def search(f, dim, how, trials, rng, cb=lambda a: None):
    """Minimises f on the unit cube. Returns the best point and every trial."""
    T = []

    def go(u):
        u = np.clip(u, 0, 1)
        v = f(u)
        T.append((v if np.isfinite(v) else 1e300, u.copy()))
        cb(len(T) / trials)
        return T[-1][0]
    if how == "tpe":
        import optuna
        optuna.logging.set_verbosity(optuna.logging.ERROR)
        st = optuna.create_study(sampler=optuna.samplers.TPESampler(seed=int(rng.integers(2 ** 31)), n_startup_trials=max(5, trials // 4)))
        st.optimize(lambda t: go(np.array([t.suggest_float(str(i), 0, 1) for i in range(dim)])), n_trials=trials)
    elif how == "rand":
        for _ in range(trials):
            go(rng.random(dim))
    else:
        N = min(max(5, trials // 5), 12)
        P = rng.random((N, dim))
        V = np.array([go(p) for p in P])
        G = max(1, trials // N - 1)
        vel, pb, pv = np.zeros_like(P), P.copy(), V.copy()
        for g in range(G):
            a = 2 * (1 - g / G)
            o = np.argsort(V)
            if how == "gwo":
                A = [P[o[j]].copy() for j in range(3)]
                P = np.mean([x - a * (2 * rng.random((N, dim)) - 1) * np.abs(2 * rng.random((N, dim)) * x - P) for x in A], 0)
            elif how == "woa":
                b = P[o[0]].copy()
                Q = P.copy()
                for i in range(N):
                    A, C = a * (2 * rng.random() - 1), 2 * rng.random()
                    if rng.random() < .5:
                        r = b if abs(A) < 1 else P[rng.integers(N)]
                        Q[i] = r - A * np.abs(C * r - P[i])
                    else:
                        l = rng.uniform(-1, 1)
                        Q[i] = np.abs(b - P[i]) * np.exp(l) * np.cos(2 * np.pi * l) + b
                P = Q
            elif how == "pso":
                b = pb[pv.argmin()]
                vel = .7 * vel + 1.5 * rng.random((N, dim)) * (pb - P) + 1.5 * rng.random((N, dim)) * (b - P)
                P = P + np.clip(vel, -.3, .3)
            elif how == "ssa":
                Q = P.copy()
                k = max(1, N // 5)
                b, w = P[o[0]].copy(), P[o[-1]].copy()
                for r_, i in enumerate(o):
                    if r_ < k:
                        Q[i] = P[i] * np.exp(-r_ / (rng.random() * G + 1e-9)) if rng.random() < .8 else P[i] + .1 * rng.standard_normal()
                    else:
                        Q[i] = b + .3 * np.abs(P[i] - b) * rng.choice([-1, 1], dim) if r_ <= N // 2 else rng.standard_normal() * np.exp((w - P[i]) / (r_ ** 2)) * .5
                P = Q
            elif how == "de":
                for i in range(N):
                    x, y_, z = P[rng.choice(N, 3, replace=False)]
                    c = np.where(rng.random(dim) < .8, x + .7 * (y_ - z), P[i])
                    c = np.clip(c, 0, 1)
                    v = go(c)
                    if v < V[i]:
                        P[i], V[i] = c, v
                continue
            else:                                                        # genetic
                E = P[o[:max(2, N // 4)]]
                Q = [E[0]]
                while len(Q) < N:
                    i, j = (min(rng.integers(0, N, 2), key=lambda q: V[q]) for _ in range(2))
                    c = np.where(rng.random(dim) < .5, P[i], P[j])
                    Q.append(np.where(rng.random(dim) < .25, c + rng.normal(0, .2, dim), c))
                P = np.array(Q)
            P = np.clip(P, 0, 1)
            V = np.array([go(p) for p in P])
            i = V < pv
            pb[i], pv[i] = P[i], V[i]
    return min(T, key=lambda t: t[0])[1], T


# ==================================================================== the forecast
MLO = [I("lags", "Lags", 0, 0, 120, "0: one season, or 6"), S("strat", "Several periods ahead", STRAT), S("mode", "What is learned", MODE, help="Trees and neighbours cannot go beyond the values they have seen. Learning changes solves this for series with a trend."), B("roll", "Window statistics", True, "Mean, spread, extremes and slope of the window"), B("cal", "Season indicators", True), B("trend", "Time as a predictor", False), I("lx", "Lags of the predictors", 0, 0, 24)]
TUN = [S("tune", "Search of the settings", SEARCH, "no", quick="no", deep="tpe"), I("trials", "Settings tried", 30, 5, 500, quick=15, deep=80)]


def _fit(key, o, f, h, seed, i=None):
    Q, v, t, b = f.train(h)
    if i is not None:
        Q, v = Q[i], v[i]
    mx, sx, my, sy = Q.mean(0), Q.std(0), v.mean(), v.std() or 1.
    sx = np.where(sx > 1e-12, sx, 1)
    m = LEARN[key][0](o, seed, f)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m.fit((Q - mx) / sx, (v - my) / sy)
    return m, (mx, sx, my, sy)


def _pre(m, k, Q):
    mx, sx, my, sy = k
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(m.predict((Q - mx) / sx), float).ravel() * sy + my


def cvloss(key, o, f, seed, folds=3):
    """Mean squared error on the last blocks, each forecast from the rows before it, one step ahead."""
    Q, v, t, b = f.train(1)
    n = len(v)
    w = max(3, int(.12 * n))
    L_ = []
    for j in range(folds, 0, -1):
        a = n - j * w
        if a < 12:
            continue
        m, k = _fit(key, o, f, 1, seed, np.arange(a))
        e = f.up(v[a:a + w], b[a:a + w] if np.ndim(b) else b) - f.up(_pre(m, k, Q[a:a + w]), b[a:a + w] if np.ndim(b) else b)
        L_.append((e ** 2).mean())
    return float(np.mean(L_)) if L_ else np.inf


def recursive(f, H, mk):
    """mk: (model, scaling) for one step."""
    z = f.z.copy()
    out = []
    for h in range(H):
        Q, sc = f.rows(z, np.array([len(z)]), 1)
        v = f.up(_pre(*mk, Q), f.base(z, np.array([len(z)]), 1, sc))
        out.append(float(np.ravel(v)[0]))
        z = np.r_[z, out[-1]]
    return np.array(out)


def mlrun(key, y, H, d, o):
    f = Feats(y, d, H, o["lags"], o["mode"], o["roll"], o["cal"], o["lx"], o["trend"])
    sp = LEARN[key][1]
    T, st = None, (d.state or {}).get("opts") if isinstance(d.state, dict) else None
    o = dict(o)
    if st:
        o |= st
    elif o.get("tune", "no") != "no" and sp:
        with np.errstate(all="ignore"):
            u, T = search(lambda u: cvloss(key, o | _dec(u, sp), f, d.seed), len(sp), o["tune"], o["trials"], d.rng(), d.cb)
        base = cvloss(key, o, f, d.seed)
        best = _dec(u, sp)
        if base <= min(t[0] for t in T):
            best = {k: o[k] for k in sp if k in o}
        o |= best
    t1 = np.array([f.n])
    m1 = _fit(key, o, f, 1, d.seed)
    M = {1: m1}
    strat = "dir" if f.past and H > 1 else o["strat"] if H > 1 else "rec"
    fr = recursive(f, H, m1) if strat in ("rec", "mean") else None
    fd = None
    if strat in ("dir", "mean"):
        fd = np.empty(H)
        for h in range(1, H + 1):
            if f.n - f.m - h < 10:
                raise ModelError("The horizon is too long for one model per horizon on this sample. Choose the recursive strategy.")
            M[h] = M.get(h) or _fit(key, o, f, h, d.seed)
            Q, sc = f.rows(y, t1, h)
            fd[h - 1] = np.ravel(f.up(_pre(*M[h], Q), f.base(y, t1, h, sc)))[0]
    elif strat == "hor":
        A = [f.train(h) for h in range(1, H + 1)]
        Q, v = np.vstack([np.column_stack([a[0], np.full(len(a[0]), h + 1.)]) for h, a in enumerate(A)]), np.concatenate([a[1] for a in A])
        if len(Q) > 20000:
            i = d.rng().choice(len(Q), 20000, replace=False)
            Q, v = Q[i], v[i]
        k = Q.mean(0), np.where(Q.std(0) > 1e-12, Q.std(0), 1), v.mean(), v.std() or 1.
        m = LEARN[key][0](o, d.seed, f)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m.fit((Q - k[0]) / k[1], (v - k[2]) / k[3])
        fd = np.empty(H)
        for h in range(1, H + 1):
            q, sc = f.rows(y, t1, h)
            fd[h - 1] = np.ravel(f.up(_pre(m, k, np.column_stack([q, [float(h)]])), f.base(y, t1, h, sc)))[0]
    elif strat == "dirrec":
        fd, ex, exf = np.empty(H), None, []
        for h in range(1, H + 1):
            Q, v, t, b = f.train(h)
            if h > 1:                                                     # what happened between the origin and the target
                Q = np.column_stack([Q] + [y[t + j] - y[t - 1] for j in range(h - 1)])
            k = Q.mean(0), np.where(Q.std(0) > 1e-12, Q.std(0), 1), v.mean(), v.std() or 1.
            m = LEARN[key][0](o, d.seed, f)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m.fit((Q - k[0]) / k[1], (v - k[2]) / k[3])
            q, sc = f.rows(y, t1, h)
            if h > 1:
                q = np.column_stack([q, (fd[:h - 1] - y[-1])[None]])
            fd[h - 1] = np.ravel(f.up(_pre(m, k, q), f.base(y, t1, h, sc)))[0]
    fc_ = fr if fd is None else fd if fr is None else (fr + fd) / 2
    lo, hi = y.min() - 3 * np.ptp(y), y.max() + 3 * np.ptp(y)
    fc_ = np.clip(fc_, lo, hi)
    Q, v, t, b = f.train(1)
    ob = getattr(m1[0], "oob_prediction_", None)
    p1 = ob * m1[1][3] + m1[1][2] if ob is not None and np.isfinite(ob).all() else _pre(*m1, Q)
    fit = np.r_[np.full(f.m, np.nan), f.up(p1, b)]
    q = None
    if hasattr(m1[0], "quant") and H >= 1 and strat == "dir":
        q = []
        for h in range(1, H + 1):
            R, sc = f.rows(y, t1, h)
            k = M[h][1]
            q.append(np.ravel(f.up(M[h][0].quant((R - k[0]) / k[1], TAUS)[0] * k[3] + k[2], f.base(y, t1, h, sc))))
        q = np.maximum.accumulate(np.array(q), 1)
    if hasattr(m1[0], "dist") and strat == "dir":
        from scipy.stats import norm
        q = []
        for h in range(1, H + 1):
            R, sc = f.rows(y, t1, h)
            k = M[h][1]
            a, s_ = M[h][0].dist((R - k[0]) / k[1])
            q.append(np.ravel(f.up((a[0] + s_[0] * norm.ppf(TAUS)) * k[3] + k[2], f.base(y, t1, h, sc))))
        q = np.array(q)
    if hasattr(m1[0], "draws") and strat == "dir":
        q, g = [], d.rng()
        for h in range(1, H + 1):
            R, sc = f.rows(y, t1, h)
            k = M[h][1]
            a, s_ = M[h][0].draws((R - k[0]) / k[1])
            w = (np.repeat(a[:, 0], 5) + g.normal(0, 1, 5 * len(s_)) * np.repeat(s_, 5)) * k[3] + k[2]
            q.append(np.quantile(f.up(w, f.base(y, t1, h, sc)), TAUS))
        q = np.array(q)
    pt = explain(key, f, m1, Q, v, b, o, T, sp, d, ob is not None) if d.show else []
    MD = {"lev": "level", "dif": "changes", "sdif": "seasonal changes", "win": "scaled by the window"}
    return Fc(fc_, fit=fit, q=q, k=min(Q.shape[1], 20) + 1, label=f"{f.p} lags, learns {MD[f.mode]}, {strat_say(strat)}", parts=pt, state=dict(opts={k: o[k] for k in sp if k in o}))


def strat_say(s):
    return {"rec": "recursive", "dir": "direct", "hor": "horizon as a predictor", "dirrec": "DirRec", "mean": "recursive and direct"}[s]


def explain(key, f, m1, Q, v, b, o, T, sp, d, oob):
    """Importance by permutation on the last fifth, effects, and what drove the next forecast."""
    m, k = m1
    n = len(v)
    a = int(.8 * n)
    pt = []
    r = d.rng()
    try:
        mh, kh = _fit(key, o, f, 1, d.seed, np.arange(a))
        e0 = ((v[a:] - _pre(mh, kh, Q[a:])) ** 2).mean()
        imp = []
        for j in range(Q.shape[1]):
            w = 0.
            for _ in range(5):
                Z = Q[a:].copy()
                Z[:, j] = Z[r.permutation(n - a), j]
                w += ((v[a:] - _pre(mh, kh, Z)) ** 2).mean() / 5
            imp.append(100 * (w / e0 - 1))
        imp = np.array(imp)
        c = np.argsort(-imp)[:15]
        pt.append(("bar", [f.names[j] for j in c], imp[c], "Importance: rise of the error, %, when a predictor is shuffled", "%"))
        pt.append(("table", pd.DataFrame([["Rows used to learn", n], ["Predictors", Q.shape[1]], ["R² on the rows used", 1 - ((v - _pre(m, k, Q)) ** 2).sum() / ((v - v.mean()) ** 2).sum()], ["R² on the last fifth, learned from the rest", 1 - e0 / ((v[a:] - v[:a].mean()) ** 2).mean()]], columns=["Item", "Value"]), "Learning", "A large gap between the two R² means that the model memorises. They refer to what is learned (" + {"lev": "the level", "dif": "the changes", "sdif": "the seasonal changes", "win": "the scaled level"}[f.mode] + ")."))
        cont = [j for j in c if len(np.unique(Q[:, j])) > 6][:4]
        D = {}
        for j in cont:                                                    # accumulated local effects (Apley and Zhu 2020)
            g = np.unique(np.quantile(Q[:, j], np.linspace(.02, .98, 21)))
            if len(g) < 4:
                continue
            i = np.clip(np.searchsorted(g, Q[:, j], "right") - 1, 0, len(g) - 2)
            A, B_ = Q.copy(), Q.copy()
            A[:, j], B_[:, j] = g[i], g[i + 1]
            df = _pre(m, k, B_) - _pre(m, k, A)
            e = np.array([df[i == q].mean() if (i == q).any() else 0 for q in range(len(g) - 1)])
            y_ = np.r_[0, np.cumsum(e)]
            D[f.names[j]] = (g, y_ - y_.mean())
        if D:
            pt.append(("ale", D, "Effect of the main predictors on what is learned", "Accumulated local effects."))
        x0 = f.rows(f.z, np.array([f.n]), 1)[0]
        base, order = Q.mean(0)[None].copy(), np.argsort(-np.abs(imp))[:12]
        S_, R_ = np.zeros(len(order)), 12
        bg = Q[r.choice(n, min(40, n), replace=False)]
        for _ in range(R_):                                               # Shapley values by random orders
            p = r.permutation(len(order))
            Z = bg.copy()
            pv = _pre(m, k, Z).mean()
            for u in p:
                Z[:, order[u]] = x0[0, order[u]]
                nv = _pre(m, k, Z).mean()
                S_[u] += (nv - pv) / R_
                pv = nv
        pt.append(("bar", [f.names[j] for j in order], S_, "What moved the forecast for the next period (Shapley values)", "Contribution"))
    except (np.linalg.LinAlgError, ValueError):
        pass
    co = getattr(m, "coef_", None)
    if co is not None and np.size(co) == Q.shape[1]:
        c = np.argsort(-np.abs(np.ravel(co)))[:20]
        pt.append(("bar", [f.names[j] for j in c if co.ravel()[j] != 0] or ["none"], np.array([co.ravel()[j] for j in c if co.ravel()[j] != 0] or [0.]), "Coefficients of the standardised predictors", ""))
    if hasattr(m, "get_params") and key == "tree":
        from sklearn.tree import export_text
        pt.append(("table", pd.DataFrame({"Rule": [q.replace("|", "·").replace("---", "") for q in export_text(m, feature_names=f.names, max_depth=4).split("\n") if q][:40]}), "Rules of the tree", "For standardised predictors; the first four levels."))
    if hasattr(m, "show"):                                                 # fuzzy systems
        t, h = m.show(f.names)
        pt.append(("table", t, h, "For standardised inputs and output."))
        from .nfuzzy import member
        pt += member(m, f.names)
    if key == "mars":
        pt.append(("table", pd.DataFrame([{"Term": " × ".join(f"max(0, {'' if s > 0 else '−'}({f.names[j]} − {c:.3f}))" for j, c, s in t) or "Constant", "Coefficient": w} for t, w in zip(m.T, m.b)]), "Basis functions", "For standardised predictors."))
    if key == "gplearn":
        ex = str(m._program)
        for j in range(Q.shape[1] - 1, -1, -1):
            ex = ex.replace(f"X{j},", f"[{f.names[j]}],").replace(f"X{j})", f"[{f.names[j]}])")
        pt.append(("table", pd.DataFrame({"Formula": [ex]}), "The formula that was found", "For standardised predictors and output."))
    if T:
        t = pd.DataFrame([{**{q: (f"{w:.4g}" if isinstance(w, float) else str(w)) for q, w in _dec(u, sp).items()}, "RMSE in validation": np.sqrt(e)} for e, u in sorted(T, key=lambda q: q[0])[:10]])
        pt.append(("table", t, f"Best settings of {len(T)} that were tried", "Validation on the last blocks of the sample, always from the past to the future. In the test period the settings chosen at the first date are kept."))
        pt.append(("line", np.arange(1, len(T) + 1), np.sqrt(np.minimum.accumulate([q[0] for q in T])), "Best error found so far", "Settings tried", "RMSE in validation"))
    return pt


def ml(key, name, opts, ref, pk, desc, when, eq="", steps=None, can=None, slow=1, sens=None, x=1, extra=(), fam="ml", mlo=None):
    st = steps or ["Make a table of lags, window statistics, season and predictors.", "Learn changes when the series has a trend or a strong season.", "Fit the learner; search its settings on the last blocks, when asked.", "Forecast each period ahead by the chosen strategy.", "Intervals from the errors of the test period."]
    ok = [q for q in opts]

    @method(key, name, fam, ok + (mlo or MLO) + (TUN if LEARN[key][1] else []) + list(extra), ref, pk, desc, when, st, eq, dict(season=1, nonlin=1) | (can or {}), x, 24, slow, sens or ("strat", ["rec", "dir", "hor"]), False, "tune")
    def fn(y, H, d, o, key=key):
        return mlrun(key, y, H, d, o)
    return fn


TR = lambda v=300, q=100, d=800: I("trees", "Trees", v, 10, 5000, quick=q, deep=d, step=50)
LEAF = lambda v=5: I("leaf", "Smallest leaf", v, 1, 200)
RATE = lambda v=.05: F("rate", "Learning rate", v, .001, 1., step=.01)

ml("ridge", "Ridge regression", [], "Hoerl and Kennard (1970)", "glmnet, scikit-learn", "Linear regression on many lags with shrinkage", "Many lags and predictors that move together. A strong and simple benchmark for all learners.", "min Σ(y − xβ)² + λΣβ²", can=dict(nonlin=0), slow=0)
ml("lasso", "Lasso family", [S("kind", "Penalty", {"lasso": "Lasso", "enet": "Elastic net", "ada": "Adaptive lasso", "aic": "Lasso, λ by AIC", "bic": "Lasso, λ by BIC"})], "Tibshirani (1996); Zou and Hastie (2005); Zou (2006)", "glmnet, HDeconometrics; Stata lasso", "Shrinks and drops lags and predictors", "Few of many predictors matter.", "min Σ(y − xβ)² + λΣ|β|", can=dict(nonlin=0), slow=0, sens=("kind", ["lasso", "enet", "ada", "bic"]))
ml("bayesreg", "Bayesian shrinkage regression", [S("kind", "Prior", {"br": "The same for all coefficients (Bayesian ridge)", "ard": "One for each coefficient (ARD)"})], "MacKay (1992); Tipping (2001)", "scikit-learn, monomvn", "The strength of the shrinkage is learned from the data", "Many predictors, no wish to choose a penalty.", "β_j ~ N(0, 1/α_j)", can=dict(nonlin=0), slow=0, sens=("kind", ["br", "ard"]))
ml("robreg", "Robust regression on lags", [S("kind", "Estimator", {"huber": "Huber", "lad": "Median regression (LAD)", "ransac": "RANSAC", "ts": "Theil and Sen"}), F("eps", "Huber threshold", 1.35, 1.01, 5., step=.05), F("alpha", "Penalty", .001, 0., 100., step=.001)], "Huber (1964); Koenker and Bassett (1978)", "MASS::rlm, quantreg; scikit-learn", "Outliers get a small weight, without being removed", "Outliers that you do not want to delete.", "min Σρ(y − xβ)", can=dict(nonlin=0), sens=("kind", ["huber", "lad"]))
ml("l2boost", "Componentwise L2 boosting", [I("steps", "Largest number of steps", 500, 20, 5000), F("rate", "Step", .1, .01, 1., step=.01)], "Bühlmann and Yu (2003); Bai and Ng (2009)", "mboost, glmboost", "Adds one predictor at a time, a little each time", "Many weak predictors.", "f_{m+1} = f_m + ν b_j x_j", can=dict(nonlin=0), slow=0)
ml("csr", "Complete subset regressions", [I("k", "Predictors in each regression", 4, 1, 20), I("models", "Regressions", 400, 20, 5000)], "Elliott, Gargano and Timmermann (2013)", "HDeconometrics::csr", "The mean of all regressions with k predictors", "Many predictors, unstable choice of the best ones.", "ŷ = mean over subsets of x_Sβ_S", can=dict(nonlin=0), slow=0, sens=("k", [2, 4, 8]))
ml("plsr", "PLS, principal components and scaled PCA", [S("kind", "Components", {"pls": "Partial least squares", "pca": "Principal components", "spca": "Scaled principal components"}), I("k", "Components", 3, 1, 20)], "Wold (1975); Stock and Watson (2002); Huang et al. (2022)", "pls; scikit-learn", "A few combinations of all predictors", "Predictors that measure the same things.", "y = β'(W'x)", can=dict(nonlin=0), slow=0, sens=("k", [1, 2, 4, 6]))
ml("knn", "Nearest neighbours", [I("k", "Neighbours", 0, 0, 200, "0: the root of the number of rows"), S("w", "Weights", {"d": "By distance", "u": "Equal", "g": "Gaussian"}), S("met", "Distance", {"l2": "Euclidean", "l1": "Manhattan", "dtw": "Dynamic time warping (lags only)"}), B("local", "Local lines instead of means", False)], "Cover and Hart (1967); Farmer and Sidorowich (1987)", "tsfknn; scikit-learn", "Finds the moments of the past that look like today", "Patterns that come back.", "ŷ = Σ w_i y_i over the nearest windows", slow=0, sens=("k", [3, 7, 15, 30]))
ml("svr", "Support vector regression", [S("kind", "Form", {"eps": "ε-SVR", "nu": "ν-SVR", "ls": "Least squares SVM"}), S("ker", "Kernel", {"rbf": "Gaussian (RBF)", "linear": "Linear", "poly": "Polynomial", "sigmoid": "Sigmoid"}), F("C", "C, cost of errors", 1., 1e-4, 1e5, step=.5), F("eps", "ε, errors without cost", .1, 0., 5., step=.01), F("gamma", "γ of the kernel", 0., 0., 100., "0: 1 / number of predictors", step=.01), F("nu", "ν", .5, .01, 1., step=.05), I("deg", "Degree", 3, 1, 6)], "Vapnik (1995); Schölkopf et al. (2000); Suykens and Vandewalle (1999)", "e1071, kernlab; scikit-learn", "Errors inside a tube cost nothing; kernels make it nonlinear", "Short and medium samples with nonlinear dynamics.", "min ½|w|² + CΣ(ξ+ξ*)", slow=0, sens=("ker", ["rbf", "linear", "poly"]))
ml("gpr", "Gaussian process on lags", [S("ker", "Kernel", {"sum": "Linear plus Matérn", "rbf": "Gaussian (RBF)", "m32": "Matérn 3/2", "m52": "Matérn 5/2", "rq": "Rational quadratic", "lin": "Linear", "ard": "Gaussian, one length for each predictor"}), I("n", "Largest number of rows", 400, 50, 3000)], "Rasmussen and Williams (2006)", "kernlab, GPfit; scikit-learn", "A distribution over functions, with its own uncertainty", "Short samples and smooth relations; intervals of the model with the direct strategy.", "f ~ GP(0, k(x, x'))", sens=("ker", ["sum", "rbf", "m52"]))
ml("tree", "Regression tree (CART)", [I("depth", "Depth", 5, 0, 30, "0: no limit"), LEAF(8), F("prune", "Pruning", 0., 0., 1., step=.005)], "Breiman et al. (1984)", "rpart; scikit-learn", "Splits the past into groups with simple rules", "To read the rules. Forests and boosting forecast better.", "ŷ = mean of the leaf", slow=0, sens=("depth", [2, 4, 8]))
ml("mtree", "Model tree (M5, Cubist type)", [LEAF(25), I("depth", "Depth", 3, 1, 10), F("ridge", "Penalty of the lines", 1., 0., 1000., step=.5), I("trees", "Committee", 1, 1, 200, deep=30)], "Quinlan (1992); Wang and Witten (1997)", "Cubist, RWeka::M5P", "A tree with a regression line in each leaf", "Linear relations that change between situations; it can go beyond the values seen.", "ŷ = xβ_leaf", slow=0, sens=("depth", [1, 3, 5]))
ml("bagging", "Bagging", [S("base", "Learner", {"tree": "Tree", "ridge": "Ridge", "knn": "Nearest neighbours", "svr": "Support vectors"}), TR(100, 40, 300), F("mf", "Share of the predictors", 1., .1, 1., step=.1)], "Breiman (1996); Inoue and Kilian (2008)", "ipred; scikit-learn", "The mean of learners on resampled rows", "To calm an unstable learner.", "ŷ = mean_b f_b(x)", sens=("base", ["tree", "ridge", "knn"]))
ml("rf", "Random forest, quantile forest", [TR(), LEAF(3), F("mf", "Share of the predictors at each split", .4, .05, 1., step=.05)], "Breiman (2001); Meinshausen (2006)", "ranger, quantregForest; scikit-learn", "Many deep trees on resampled rows and predictors", "Nonlinear relations and interactions, with little tuning. The direct strategy gives quantiles of the forest itself.", "ŷ = mean_b tree_b(x)", sens=("mf", [.2, .4, .8]))
ml("extra", "Extremely randomised trees", [TR(), LEAF(3), F("mf", "Share of the predictors at each split", .6, .05, 1., step=.05)], "Geurts, Ernst and Wehenkel (2006)", "ranger (extratrees); scikit-learn", "Trees with random cut points", "Noisy series, when a forest still memorises.", "ŷ = mean_b tree_b(x)", sens=("mf", [.2, .6, 1.]))
ml("ada", "AdaBoost", [TR(100, 40, 300), I("depth", "Depth", 4, 1, 15), RATE(.1), S("loss", "Loss", {"linear": "Linear", "square": "Square", "exponential": "Exponential"})], "Freund and Schapire (1997); Drucker (1997)", "adabag; scikit-learn", "Gives more weight to the rows with large errors", "Clean series with difficult turning points.", "ŷ = weighted median of the trees")
ml("gbm", "Gradient boosting", [TR(200, 80, 600), RATE(), I("depth", "Depth", 3, 1, 12), F("sub", "Share of the rows", .7, .1, 1., step=.05), LEAF(5), S("loss", "Loss", {"squared_error": "Squares", "absolute_error": "Absolute errors", "huber": "Huber"})], "Friedman (2001, 2002)", "gbm; scikit-learn", "Trees one after the other, each on the errors that are left", "Nonlinear relations in medium samples.", "f_m = f_{m−1} + ν tree_m", sens=("depth", [1, 3, 5]))
ml("hgb", "Histogram gradient boosting", [TR(200, 80, 600), RATE(), I("depth", "Depth", 0, 0, 20, "0: no limit"), LEAF(10), F("l2", "L2 penalty", 1., 0., 100., step=.5)], "Ke et al. (2017)", "scikit-learn", "Boosting on binned values: fast for long series", "Thousands of periods.", "f_m = f_{m−1} + ν tree_m")
ml("xgb", "XGBoost", [S("boost", "Booster", {"gbtree": "Trees", "dart": "Trees with dropout (DART)", "gblinear": "Linear"}), TR(200, 80, 600), RATE(), I("depth", "Depth", 3, 1, 12), F("sub", "Share of the rows", .8, .1, 1., step=.05), F("col", "Share of the predictors", .8, .1, 1., step=.05), F("l2", "L2 penalty", 1., 0., 100., step=.5), F("l1", "L1 penalty", 0., 0., 100., step=.5), LEAF(3), S("loss", "Loss", {"reg:squarederror": "Squares", "reg:absoluteerror": "Absolute errors", "reg:pseudohubererror": "Huber"})], "Chen and Guestrin (2016)", "xgboost", "Regularised boosting, winner of many contests", "Many predictors and interactions.", "Σ l(y, f) + Σ(γT + ½λ|w|²)", sens=("boost", ["gbtree", "dart", "gblinear"]))
ml("lgbm", "LightGBM", [S("boost", "Type", {"gbdt": "Boosting", "dart": "Boosting with dropout (DART)", "rf": "Random forest"}), TR(200, 80, 600), RATE(), I("leaves", "Leaves", 8, 2, 255), LEAF(10), F("sub", "Share of the rows", .8, .1, .99, step=.05), F("col", "Share of the predictors", .8, .1, 1., step=.05), F("l2", "L2 penalty", 1., 0., 100., step=.5), B("lin", "A line in each leaf", False), S("loss", "Loss", {"l2": "Squares", "l1": "Absolute errors", "huber": "Huber"})], "Ke et al. (2017); winners of the M5 competition", "lightgbm", "Trees grown leaf by leaf; the method behind the best entries of M5", "Long series, many predictors.", "f_m = f_{m−1} + ν tree_m", sens=("leaves", [4, 8, 31]))
ml("cat", "CatBoost", [TR(200, 80, 600), RATE(), I("depth", "Depth", 4, 1, 10), F("l2", "L2 penalty", 3., 0., 100., step=.5), S("boost", "Boosting", {"Plain": "Plain", "Ordered": "Ordered"})], "Prokhorenkova et al. (2018)", "catboost", "Symmetric trees with ordered boosting", "Small samples, where other boosting memorises.", "f_m = f_{m−1} + ν tree_m")
ml("ngb", "NGBoost: boosting of a distribution", [TR(200, 80, 500), RATE(.04), I("depth", "Depth", 2, 1, 8), LEAF(8)], "Duan et al. (2020)", "ngboost", "Boosts the mean and the spread together", "When the uncertainty changes with the situation. The direct strategy gives its own intervals.", "y|x ~ N(μ(x), σ²(x))", sens=("depth", [1, 2, 4]))
ml("bart", "Bayesian additive regression trees", [I("trees", "Trees", 50, 10, 300), I("burn", "First draws left out", 200, 50, 5000, quick=100, deep=1000, step=50), I("keep", "Draws", 400, 100, 10000, quick=200, deep=2000, step=100), F("k", "Shrinkage k", 2., .5, 5., step=.5)], "Chipman, George and McCulloch (2010); Clark et al. (2023)", "BART, dbarts", "A sum of small trees with priors, and intervals of its own", "Nonlinear macroeconomic relations in short samples.", "y = Σ_j g(x; T_j, M_j) + ε", sens=("k", [1., 2., 3.]))
ml("mars", "MARS: adaptive splines", [I("terms", "Largest number of terms", 21, 3, 101), I("degree", "Interactions", 1, 1, 3), F("pen", "Penalty of GCV", 3., 0., 10., step=.5)], "Friedman (1991); Lewis and Stevens (1991)", "earth; pyearth", "Broken lines whose corners are found by the data", "Thresholds of unknown number; the terms can be read.", "f = Σ b_m Π max(0, ±(x_j − c))", sens=("degree", [1, 2]))
ml("gamml", "Additive model with splines (GAM)", [I("knots", "Knots", 5, 3, 20), B("inter", "Products of the first lags", False)], "Hastie and Tibshirani (1990); GEFCom competitions", "mgcv; pygam", "A smooth curve for each predictor", "Energy demand, where temperature acts as a curve.", "y = Σ f_j(x_j)", slow=0, sens=("knots", [3, 5, 8]))
ml("ppr", "Projection pursuit regression", [I("terms", "Directions", 2, 1, 10), I("knots", "Knots", 6, 4, 15), F("ridge", "Penalty", 1., 0., 100., step=.5)], "Friedman and Stuetzle (1981)", "stats::ppr", "Smooth functions of a few combinations of the lags", "Interactions of many lags.", "y = Σ g_m(w_m'x)", slow=0, sens=("terms", [1, 2, 4]))
ml("rulefit", "RuleFit", [TR(60, 30, 150), I("depth", "Depth of the rules", 3, 2, 6)], "Friedman and Popescu (2008)", "pre; imodels", "Rules from trees, chosen by the lasso", "When readable rules are wanted.", "y = Σ a_k rule_k(x) + Σ b_j x_j")
ml("elm", "Extreme learning machines, RVFL", [S("kind", "Form", {"elm": "Extreme learning machine", "rvfl": "With direct links (RVFL)", "ker": "Kernel ELM"}), I("units", "Hidden units", 50, 2, 1000), F("ridge", "Penalty", 1., 0., 1e4, step=.1), S("act", "Activation", {"tanh": "tanh", "sig": "Sigmoid", "relu": "ReLU", "rbf": "Gaussian", "sin": "Sine"}), I("nets", "Networks averaged", 20, 1, 200)], "Pao, Park and Sobajic (1994); Huang, Zhu and Siew (2006)", "nnfor::elm, elmNNRcpp", "A random hidden layer; only the output is estimated", "Very fast nonlinear models.", "ŷ = β'g(Wx + b), W random", slow=0, sens=("kind", ["elm", "rvfl", "ker"]))
ml("rbfnet", "Radial basis and regression networks", [S("kind", "Network", {"rbf": "Radial basis functions", "grnn": "General regression network (GRNN)"}), I("units", "Centres", 20, 2, 300), F("width", "Width", 1.5, .05, 20., step=.1), F("ridge", "Penalty", .1, 0., 1e3, step=.1)], "Broomhead and Lowe (1988); Specht (1991)", "RSNNS, tsfgrnn", "Similarity to typical situations", "Local patterns.", "ŷ = Σ w_k exp(−|x − c_k|²/2σ²)", slow=0, sens=("kind", ["rbf", "grnn"]))
ml("esn", "Echo state network (reservoir)", [I("units", "Units of the reservoir", 100, 10, 1000), F("rho", "Spectral radius", .9, .05, 1.5, step=.05), F("leak", "Leak", .5, .05, 1., step=.05), F("ridge", "Penalty", 1., 0., 1e4, step=.1), I("nets", "Networks averaged", 8, 1, 50)], "Jaeger (2001); Lukoševičius and Jaeger (2009)", "echos, reservoirnet", "A fixed random recurrent network; only the output is estimated", "Dynamics with memory, without long training.", "h_t = (1−a)h_{t−1} + a tanh(W_in x + W h)", slow=0, sens=("rho", [.5, .9, 1.2]))
ml("gmdh", "GMDH polynomial network", [I("layers", "Largest number of layers", 3, 1, 8), I("width", "Units kept in each layer", 8, 2, 30)], "Ivakhnenko (1968)", "GMDH, gmdh", "Quadratic functions of pairs, layer after layer, kept by their errors on held-out rows", "Short samples; the network finds its own size.", "z = a + bu + cv + duv + eu² + fv²", slow=0, sens=("layers", [1, 2, 4]))
ml("gplearn", "Genetic programming (symbolic regression)", [I("pop", "Population", 500, 50, 10000, quick=200, deep=2000, step=50), I("gen", "Generations", 12, 2, 200, quick=6, deep=40), F("pars", "Price of length", .005, 0., 1., step=.001)], "Koza (1992)", "gplearn, rgp", "Looks for a formula by evolution", "When a formula that can be written is wanted.", "", slow=2, sens=None)
ml("nnar", "Neural network autoregression (NNAR, MLP)", [I("units", "Hidden units", 0, 0, 500, "0: half the predictors"), I("layers", "Hidden layers", 1, 1, 4), S("act", "Activation", {"tanh": "tanh", "relu": "ReLU", "logistic": "Sigmoid"}), F("alpha", "Weight decay", .1, 0., 100., step=.05), I("nets", "Networks averaged", 10, 1, 100, quick=4, deep=30), S("solver", "Training", {"lbfgs": "L-BFGS", "adam": "Adam"})], "Zhang, Patuwo and Hu (1998); Hyndman and Athanasopoulos (2021)", "forecast::nnetar, nnfor::mlp", "Small feed-forward networks on lags, averaged", "Nonlinear dynamics with some hundred periods.", "ŷ = b + v'g(Wx + c)", sens=("layers", [1, 2]))
