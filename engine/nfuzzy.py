"""Fuzzy rules learned from lagged values: Wang and Mendel, Takagi and Sugeno, ANFIS, interval type-2, neo-fuzzy neurons, local linear trees, evolving systems, fuzzy regression functions, cognitive maps.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from . import mlf
from .base import ModelError
from .fc import B, F, I, S
from .fuzzy import fcm, umem, validity
from .mlf import LEARN, ml


def inputs(X, y, q):
    """The q inputs that explain most, added one at a time."""
    n, p = X.shape
    q = min(q, p)
    if q >= p:
        return np.arange(p)
    r, R, out = y - y.mean(), X - X.mean(0), []
    for _ in range(q):
        v = (R ** 2).sum(0)
        c = np.where(v > 1e-9 * n, (R.T @ r) ** 2 / np.where(v > 0, v, 1), -1)
        c[out] = -1
        j = int(np.argmax(c))
        if c[j] <= 0:
            break
        out.append(j)
        u = R[:, j] / np.sqrt(v[j])
        r = r - u * (u @ r)
        R = R - np.outer(u, u @ R)
    return np.array(out or [0])


def solve(H, y, lam, free=()):
    R = np.full(H.shape[1], float(lam))
    R[list(free)] = 1e-6
    return np.linalg.solve(H.T @ H + np.diag(R * len(H) / 100 + 1e-9), H.T @ y)


class Fz:
    """Shared by all: the inputs that enter the rules."""
    nin = 4

    def pick(self, X, y):
        self.j = inputs(X, y, self.nin)
        return X[:, self.j]


# ==================================================================== Wang and Mendel
class WangMendel(Fz):
    """Rules read off the data: each case gives a rule; of rules with the same premise the strongest stays, or all are averaged."""

    def __init__(self, k=5, nin=3, wt="mean"):
        self.k, self.nin, self.wt = k, nin, wt

    def _m(self, Z):
        U = np.maximum(0, 1 - np.abs(np.clip(Z, self.lo, self.hi)[:, :, None] - self.C[None]) / self.w[None, :, None])
        return U

    def fit(self, X, y):
        Z = self.pick(X, y)
        self.lo, self.hi = Z.min(0), Z.max(0)
        self.C = np.linspace(self.lo, np.where(self.hi > self.lo, self.hi, self.lo + 1), self.k).T
        self.w = self.C[:, 1] - self.C[:, 0]
        U = self._m(Z)
        L, d = U.argmax(2), U.max(2).prod(1)
        self.R, i = np.unique(L, axis=0, return_inverse=True)
        i = np.ravel(i)
        if self.wt == "max":                                                   # the case with the largest degree
            o = np.lexsort((d, i))
            last = np.r_[np.flatnonzero(np.diff(i[o])), len(o) - 1]
            self.v = y[o[last]]
        else:
            self.v = np.bincount(i, d * y) / np.maximum(np.bincount(i, d), 1e-12)
        self.n = np.bincount(i)
        self.y0 = y.mean()
        return self

    def predict(self, X):
        U = self._m(X[:, self.j])
        W = np.ones((len(X), len(self.R)))
        for q in range(U.shape[1]):
            W *= U[:, q][:, self.R[:, q]]
        s = W.sum(1)
        o = np.where(s > 1e-9, W @ self.v / np.where(s > 1e-9, s, 1), np.nan)
        z = ~np.isfinite(o)
        if z.any():                                                            # no rule answers: the nearest one
            G = np.array([[self.C[q, r[q]] for q in range(len(r))] for r in self.R])
            D = ((X[z][:, self.j][:, None] - G) ** 2).sum(-1)
            o[z] = self.v[D.argmin(1)]
        return o

    def show(self, N):
        w = np.array(["very low", "low", "middle", "high", "very high"]) if self.k == 5 else np.array(["low", "middle", "high"]) if self.k == 3 else np.array([f"level {i + 1}" for i in range(self.k)])
        o = np.argsort(-self.n)[:25]
        return pd.DataFrame([{"If": " and ".join(f"{N[self.j[q]]} is {w[r[q]]}" for q in range(len(r))), "Then (std. deviations)": self.v[i], "Cases": int(self.n[i])} for i, r in ((i, self.R[i]) for i in o)]), f"The {len(o)} rules with most cases, of {len(self.R)}"


# ==================================================================== Takagi and Sugeno with clusters
class TSK(Fz):
    """Premises from clusters, linear conclusions; local or joint least squares."""

    def __init__(self, k=3, nin=4, clus="fcm", con="lin", est="loc", ridge=1., seed=1):
        self.k, self.nin, self.clus, self.con, self.est, self.ridge, self.seed = k, nin, clus, con, est, ridge, seed

    def _w(self, Z):
        L = -.5 * (((Z[:, None] - self.C) / self.s) ** 2).sum(-1)
        W = np.exp(L - L.max(1, keepdims=True))
        return W / W.sum(1, keepdims=True)

    def _q(self, X):
        return np.ones((len(X), 1)) if self.con == "con" else np.column_stack([np.ones(len(X)), X])

    def fit(self, X, y):
        Z = self.pick(X, y)
        A = np.column_stack([Z, y])
        k = min(self.k, max(2, len(X) // 12))
        if self.clus == "sub":                                                 # Chiu's potentials in all dimensions
            r = np.ptp(A, axis=0)
            Y_ = (A - A.min(0)) / np.where(r > 0, r, 1)
            D = ((Y_[:, None] - Y_[None]) ** 2).sum(-1) if len(A) <= 1500 else None
            if D is None:
                C, U = fcm(A, k, seed=self.seed)
            else:
                P, C = np.exp(-16 * D / A.shape[1]).sum(1), []
                for _ in range(k):
                    i = int(np.argmax(P))
                    if C and P[i] < .1 * p0:
                        break
                    p0 = P[i] if not C else p0
                    C.append(A[i])
                    P = P - P[i] * np.exp(-16 * D[i] / A.shape[1] / 2.25)
                C = np.array(C)
                U = umem(A, C)
        elif self.clus == "gk":
            from sklearn.mixture import GaussianMixture
            g = GaussianMixture(k, covariance_type="full" if len(X) > 15 * k * A.shape[1] else "diag", reg_covar=1e-3, random_state=self.seed).fit(A)
            C, U = g.means_, g.predict_proba(A)
        else:
            C, U = fcm(A, k, seed=self.seed)
        self.U = U
        W = U ** 2
        self.C = C[:, :-1]
        self.s = np.sqrt(np.maximum((W[:, :, None] * (Z[:, None] - self.C) ** 2).sum(0) / np.maximum(W.sum(0)[:, None], 1e-12), .05))
        G, Q = self._w(Z), self._q(X)
        k, p = len(self.C), Q.shape[1]
        if self.est == "loc":
            self.b = np.array([np.linalg.solve(Q.T @ (G[:, [i]] * Q) + np.diag(np.r_[1e-6, np.full(p - 1, self.ridge)]) * len(X) / (50 * k), Q.T @ (G[:, i] * y)) for i in range(k)])
        else:
            self.b = solve((G[:, :, None] * Q[:, None]).reshape(len(X), -1), y, self.ridge, range(0, k * p, p)).reshape(k, p)
        self.val = validity(A, C, U)
        self.share = G.mean(0)
        return self

    def predict(self, X):
        return (self._w(X[:, self.j]) * (self._q(X) @ self.b.T)).sum(1)

    def show(self, N):
        return pd.DataFrame([{"Rule": i + 1, "If": " and ".join(f"{N[j]} ≈ {self.C[i, q]:.2f} (± {self.s[i, q]:.2f})" for q, j in enumerate(self.j)), "Share of the cases, %": 100 * self.share[i], "Constant": self.b[i, 0]} | ({"Strongest coefficient": f"{N[int(np.argmax(np.abs(self.b[i, 1:])))]}: {self.b[i, 1:][np.argmax(np.abs(self.b[i, 1:]))]:.2f}"} if self.con != "con" else {}) for i in range(len(self.C))]), f"Rules. Partition coefficient {self.val[0]:.3f}, partition entropy {self.val[1]:.3f}, Xie and Beni {self.val[2]:.3f}"


# ==================================================================== ANFIS and interval type-2
class Anf(Fz):
    """Jang (1993): Gaussian memberships, linear conclusions; hybrid learning, back-propagation or a swarm. Also wavelet conclusions and interval type-2 sets."""

    def __init__(self, k=3, nin=3, part="scat", con="lin", train="hyb", epochs=60, rate=.03, fou=0., ridge=1., seed=1):
        self.k, self.nin, self.part, self.con, self.train, self.epochs, self.rate, self.fou, self.ridge, self.seed = k, nin, part, con, train, epochs, rate, fou, ridge, seed

    def _w(self, Z, C, s):
        """Normalised strength of the rules; with a footprint the mean of the lower and the upper one."""
        if self.part == "grid":
            e = -.5 * ((Z[:, :, None] - C[None]) / s[None]) ** 2                # n x inputs x sets
            L = e[:, np.arange(e.shape[1])[None], self.R].sum(2)
        else:
            L = (-.5 * ((Z[:, None] - C[None]) / s[None]) ** 2).sum(2)
        if not self.fou:
            W = np.exp(L - L.max(1, keepdims=True))
            return W / W.sum(1, keepdims=True), None
        U = np.exp((L - L.max(1, keepdims=True)) / (1 + self.fou) ** 2)
        D = np.exp((L - L.max(1, keepdims=True)) / max(1 - self.fou, .05) ** 2) * (1 - self.fou / 2)
        W = (U / U.sum(1, keepdims=True) + D / D.sum(1, keepdims=True)) / 2     # Nie and Tan / Begian, Melek and Mendel
        return W, (U, D)

    def _q(self, X):
        if self.con == "con":
            return np.ones((len(X), 1))
        if self.con == "wav":                                                  # wavelet conclusions (Abiyev and Kaynak)
            Z = X[:, self.j]
            return np.column_stack([np.ones(len(X)), X, (1 - Z ** 2) * np.exp(-Z ** 2 / 2)])
        return np.column_stack([np.ones(len(X)), X])

    def _ls(self, Z, Q, y, C, s):
        W, _ = self._w(Z, C, s)
        H = (W[:, :, None] * Q[:, None]).reshape(len(Z), -1)
        b = solve(H, y, self.ridge, range(0, H.shape[1], Q.shape[1]))
        return b.reshape(W.shape[1], -1), W, H @ b

    def fit(self, X, y):
        Z = self.pick(X, y)
        n, q = Z.shape
        r = np.random.default_rng(self.seed)
        self.k = min(self.k, max(2, n // 12))
        if self.part == "grid":
            while self.k ** q > max(4, n // 6) and q > 1:                       # rules grow as k^inputs
                q -= 1
                self.j = self.j[:q]
                Z = Z[:, :q]
            self.k = max(2, min(self.k, int((n // 4) ** (1 / q))))
            self.R = np.array(np.meshgrid(*[np.arange(self.k)] * q, indexing="ij")).reshape(q, -1).T
            C = np.quantile(Z, np.linspace(.05, .95, self.k), axis=0).T + 1e-6 * np.arange(self.k)
            s = np.repeat(np.maximum(np.ptp(Z, axis=0) / (2 * max(self.k - 1, 1)), .1)[:, None], self.k, 1)
        else:
            C, U = fcm(np.column_stack([Z, y]), self.k, seed=self.seed)
            W = U ** 2
            C = C[:, :-1]
            s = np.sqrt(np.maximum((W[:, :, None] * (Z[:, None] - C) ** 2).sum(0) / W.sum(0)[:, None], .05))
        Q = self._q(X)
        v = max(5, n // 5)
        tr, va = np.arange(n - v), np.arange(n - v, n)
        pack = lambda C, s: np.r_[C.ravel(), np.log(s).ravel()]
        un = lambda t: (t[:C.size].reshape(C.shape), np.exp(np.clip(t[C.size:], -3, 2.5)).reshape(s.shape))

        def loss(t, full=False):
            c_, s_ = un(t)
            b, W, f = self._ls(Z[tr], Q[tr], y[tr], c_, s_)
            g = (self._w(Z[va], c_, s_)[0] * (Q[va] @ b.T)).sum(1)
            return (np.mean((y[tr] - f) ** 2), np.mean((y[va] - g) ** 2)) if full else .5 * np.mean((y[tr] - f) ** 2) + .5 * np.mean((y[va] - g) ** 2)
        t = pack(C, s)
        self.hist = [loss(t, True)]
        best, bt = self.hist[0][1], t.copy()
        if self.train in ("hyb", "bp"):
            m_, v_ = np.zeros_like(t), np.zeros_like(t)
            bb = self._ls(Z[tr], Q[tr], y[tr], *un(t))[0]
            for ep in range(1, self.epochs + 1):
                c_, s_ = un(t)
                if self.train == "hyb":                                        # forward: least squares; backward: gradient for the premises
                    bb = self._ls(Z[tr], Q[tr], y[tr], c_, s_)[0]
                g, gb = self._grad(Z[tr], Q[tr], y[tr], c_, s_, bb)
                m_, v_ = .9 * m_ + .1 * g, .999 * v_ + .001 * g ** 2
                t = t - self.rate * (m_ / (1 - .9 ** ep)) / (np.sqrt(v_ / (1 - .999 ** ep)) + 1e-8)
                if self.train == "bp":
                    bb = bb - self.rate * gb
                if ep % 3 == 0 or ep == self.epochs:
                    q_ = loss(t, True)
                    self.hist.append(q_)
                    if q_[1] < best - 1e-9:
                        best, bt, at = q_[1], t.copy(), ep
                    elif len(self.hist) > 9 and min(h[1] for h in self.hist[-8:]) > best:
                        break
        elif self.train != "no":                                               # swarm or evolution on the premises
            T0 = t.copy()
            w = np.r_[np.full(C.size, .8), np.full(s.size, .7)]
            u, T = mlf.search(lambda u: loss(T0 + (2 * u - 1) * w), len(t), self.train, max(40, self.epochs * 2), r)
            h = np.minimum.accumulate([a[0] for a in T])
            self.hist += [(v, v) for v in h[:: max(1, len(h) // 30)]]
            if min(a[0] for a in T) < loss(T0):
                bt = T0 + (2 * u - 1) * w
        self.C, self.s = un(bt)
        self.b, W, _ = self._ls(Z, Q, y, self.C, self.s)
        self.share = W.mean(0)
        return self

    def _grad(self, Z, Q, y, C, s, b):
        """Gradient of the mean squared error with respect to centres and log widths, and to the conclusions."""
        n = len(y)
        W, uu = self._w(Z, C, s)
        Y_ = Q @ b.T
        f = (W * Y_).sum(1)
        e = 2 * (f - y) / n
        if uu is None:
            G = e[:, None] * W * (Y_ - f[:, None])                              # with respect to the log strength
        else:
            G = 0
            for U, d in ((uu[0], (1 + self.fou) ** 2), (uu[1], max(1 - self.fou, .05) ** 2)):
                V = U / U.sum(1, keepdims=True)
                G = G + .5 * e[:, None] * V * (Y_ - (V * Y_).sum(1)[:, None]) / d
        gb = (W * e[:, None]).T @ Q
        if self.part == "grid":
            gc, gs = np.zeros_like(C), np.zeros_like(s)
            for i in range(C.shape[0]):
                for j in range(C.shape[1]):
                    g = G[:, self.R[:, i] == j].sum(1)
                    z = (Z[:, i] - C[i, j]) / s[i, j]
                    gc[i, j], gs[i, j] = g @ z / s[i, j], g @ z ** 2
        else:
            z = (Z[:, None] - C) / s
            gc, gs = (G[:, :, None] * z / s).sum(0), (G[:, :, None] * z ** 2).sum(0)
        return np.r_[gc.ravel(), gs.ravel()], gb

    def predict(self, X):
        return (self._w(X[:, self.j], self.C, self.s)[0] * (self._q(X) @ self.b.T)).sum(1)

    def show(self, N):
        if self.part == "grid":
            r = [{"Rule": i + 1, "If": " and ".join(f"{N[self.j[q]]} ≈ {self.C[q, a[q]]:.2f} (± {self.s[q, a[q]]:.2f})" for q in range(len(a))), "Share of the cases, %": 100 * self.share[i], "Constant": self.b[i, 0]} for i, a in enumerate(self.R)]
        else:
            r = [{"Rule": i + 1, "If": " and ".join(f"{N[j]} ≈ {self.C[i, q]:.2f} (± {self.s[i, q]:.2f})" for q, j in enumerate(self.j)), "Share of the cases, %": 100 * self.share[i], "Constant": self.b[i, 0]} for i in range(len(self.C))]
        return pd.DataFrame(sorted(r, key=lambda v: -v["Share of the cases, %"])[:30]), "Rules after learning, inputs in standard deviations"


# ==================================================================== neo-fuzzy neuron
class Neo(Fz):
    """Yamakawa (1992): every input has its own chain of triangular sets; the effects add up."""

    def __init__(self, k=5, nin=8, ridge=1.):
        self.k, self.nin, self.ridge = k, nin, ridge

    def _h(self, Z):
        U = np.maximum(0, 1 - np.abs(np.clip(Z, self.lo, self.hi)[:, :, None] - self.C[None]) / self.w[None, :, None])
        return U.reshape(len(Z), -1)

    def fit(self, X, y):
        Z = self.pick(X, y)
        self.lo, self.hi = np.quantile(Z, .01, axis=0), np.quantile(Z, .99, axis=0)
        self.hi = np.where(self.hi > self.lo, self.hi, self.lo + 1)
        self.C = np.linspace(self.lo, self.hi, self.k).T
        self.w = self.C[:, 1] - self.C[:, 0]
        H = self._h(Z)
        D = np.kron(np.eye(Z.shape[1]), np.diff(np.eye(self.k), 2, axis=0)) if self.k > 2 else np.zeros((1, H.shape[1]))
        self.a = y.mean()
        self.b = np.linalg.solve(H.T @ H + self.ridge * D.T @ D * len(X) / 100 + 1e-3 * len(X) / 100 * np.eye(H.shape[1]), H.T @ (y - self.a))
        return self

    def predict(self, X):
        return self.a + self._h(X[:, self.j]) @ self.b

    def show(self, N):
        b = self.b.reshape(len(self.j), self.k)
        return pd.DataFrame([{"Input": N[j]} | {f"Set {i + 1}": b[q, i] for i in range(self.k)} | {"Range of the effect": np.ptp(b[q])} for q, j in enumerate(self.j)]).sort_values("Range of the effect", ascending=False), "Weights of the sets: effect of each input from its low to its high values"


# ==================================================================== LOLIMOT
class Lolimot(Fz):
    """Nelles (2001): the worst local linear model is cut in half along the input that helps most."""

    def __init__(self, k=8, nin=5, smooth=.33, ridge=1.):
        self.k, self.nin, self.smooth, self.ridge = k, nin, smooth, ridge

    def _w(self, Z, Bx):
        C, s = (Bx[:, 0] + Bx[:, 1]) / 2, np.maximum(self.smooth * (Bx[:, 1] - Bx[:, 0]), .05)
        L = -.5 * (((Z[:, None] - C) / s) ** 2).sum(-1)
        W = np.exp(L - L.max(1, keepdims=True))
        return W / W.sum(1, keepdims=True)

    def _fit(self, Z, Q, y, Bx):
        W = self._w(Z, Bx)
        P = np.diag(np.r_[1e-6, np.full(Q.shape[1] - 1, self.ridge)]) * len(y) / (50 * len(Bx))
        b = np.array([np.linalg.solve(Q.T @ (W[:, [i]] * Q) + P, Q.T @ (W[:, i] * y)) for i in range(len(Bx))])
        f = (W * (Q @ b.T)).sum(1)
        return b, W, f

    def fit(self, X, y):
        Z = self.pick(X, y)
        n, q = Z.shape
        Q = np.column_stack([np.ones(n), X])
        lo, hi = Z.min(0) - 1e-9, Z.max(0) + 1e-9
        v = max(5, n // 5)
        Bx = np.array([[lo, hi]])
        self.hist, K = [], []
        for _ in range(self.k):
            b, W, f = self._fit(Z, Q, y, Bx)
            bt = self._fit(Z[:-v], Q[:-v], y[:-v], Bx)[0]
            K.append((np.mean((y[-v:] - (self._w(Z[-v:], Bx) * (Q[-v:] @ bt.T)).sum(1)) ** 2), Bx.copy()))
            self.hist.append((np.mean((y - f) ** 2), K[-1][0]))
            if len(Bx) >= self.k:
                break
            i = int(np.argmax(((y - f) ** 2) @ W))
            best = None
            for d in range(q):
                m = (Bx[i, 0, d] + Bx[i, 1, d]) / 2
                A, C = Bx[i].copy(), Bx[i].copy()
                A[1, d], C[0, d] = m, m
                N = np.concatenate([np.delete(Bx, i, 0), A[None], C[None]])
                e = np.mean((y - self._fit(Z, Q, y, N)[2]) ** 2)
                if best is None or e < best[0]:
                    best = e, N
            Bx = best[1]
        self.B = min(K, key=lambda t: t[0])[1]
        self.b, W, _ = self._fit(Z, Q, y, self.B)
        self.share = W.mean(0)
        return self

    def predict(self, X):
        return (self._w(X[:, self.j], self.B) * (np.column_stack([np.ones(len(X)), X]) @ self.b.T)).sum(1)

    def show(self, N):
        return pd.DataFrame([{"Region": i + 1} | {N[j]: f"{b[0, q]:.2f} to {b[1, q]:.2f}" for q, j in enumerate(self.j)} | {"Share of the cases, %": 100 * self.share[i]} for i, b in enumerate(self.B)]), "Regions with their own linear model, chosen on the last fifth"


# ==================================================================== evolving systems
class Evolve(Fz):
    """Rules are born as the data arrive: potentials (Angelov and Filev) or evolving clusters (Kasabov and Song); recursive least squares with forgetting."""

    def __init__(self, kind="ets", radius=.6, nin=4, forget=.99, mx=12):
        self.kind, self.radius, self.nin, self.forget, self.mx = kind, radius, nin, forget, mx

    def _w(self, Z):
        D = ((Z[:, None] - np.array(self.C)) ** 2).sum(-1) / Z.shape[1]
        if self.kind == "den":                                                 # only the nearest rules answer
            k = min(3, D.shape[1])
            D = np.where(D <= np.partition(D, k - 1, 1)[:, [k - 1]], D, np.inf)
        L = -4 * D / self.radius ** 2 / 2
        W = np.exp(L - L.max(1, keepdims=True))
        return W / W.sum(1, keepdims=True)

    def fit(self, X, y):
        Z = self.pick(X, y)
        n, Q = len(X), np.column_stack([np.ones(len(X)), X])
        p = Q.shape[1]
        self.C, self.b, P, Pot, self.born = [Z[0].copy()], [np.zeros(p)], [np.eye(p) * 50], [1.], [0]
        s1, s2, s3 = np.zeros(Z.shape[1]), 0., 0
        for t in range(n):
            z = Z[t]
            if t:
                s1, s2, s3 = s1 + Z[t - 1], s2 + Z[t - 1] @ Z[t - 1], s3 + 1
                q = Z.shape[1]
                if self.kind == "ets":
                    pt = s3 / (s3 * ((z @ z) / q + 1) + s2 / q - 2 * (z @ s1) / q)
                    d = [((z - Z[t - 1]) ** 2).sum() / q for _ in self.C]
                    Pot = [s3 * a / max(s3 - 1 + a + a * ((c - Z[t - 1]) ** 2).sum() / q, 1e-9) if s3 > 1 else a for a, c in zip(Pot, self.C)]
                    D = np.array([((z - c) ** 2).sum() / q for c in self.C])
                    if (pt > max(Pot) or pt < min(Pot)) and len(self.C) < self.mx:
                        i = int(np.argmin(D))
                        if np.sqrt(D[i]) < self.radius / 2:                    # close to an old rule: replaces it
                            self.C[i], Pot[i] = z.copy(), pt
                        else:
                            self._new(z, P, t), Pot.append(pt)
                else:
                    D = np.array([((z - c) ** 2).sum() / q for c in self.C])
                    if np.sqrt(D.min()) > self.radius and len(self.C) < self.mx:
                        self._new(z, P, t)
                    else:
                        i = int(np.argmin(D))
                        self.C[i] = self.C[i] + .05 * (z - self.C[i])
            w = self._w(z[None])[0]
            for i in np.flatnonzero(w > 1e-4):                                 # weighted recursive least squares
                g = P[i] @ Q[t]
                k = w[i] * g / (self.forget + w[i] * (Q[t] @ g))
                self.b[i] = self.b[i] + k * (y[t] - Q[t] @ self.b[i])
                P[i] = (P[i] - np.outer(k, g)) / self.forget
                if np.trace(P[i]) > 1e6:
                    P[i] = np.eye(p) * 50
        self.share = self._w(Z).mean(0)
        return self

    def _new(self, z, P, t):
        w = self._w(z[None])[0]
        self.C.append(z.copy())
        self.b.append(sum(a * b for a, b in zip(w, self.b)))
        P.append(np.eye(P[0].shape[0]) * 50)
        self.born.append(t)

    def predict(self, X):
        return (self._w(X[:, self.j]) * (np.column_stack([np.ones(len(X)), X]) @ np.array(self.b).T)).sum(1)

    def show(self, N):
        return pd.DataFrame([{"Rule": i + 1, "Born after … cases": self.born[i], "Centre": ", ".join(f"{N[j]} {c[q]:.2f}" for q, j in enumerate(self.j)), "Share of the cases, %": 100 * self.share[i]} for i, c in enumerate(self.C)]), "Rules in the order of their birth"


# ==================================================================== fuzzy regression functions
class Frf(Fz):
    """Turksen (2008): one regression for each fuzzy cluster, with functions of the membership as extra inputs."""

    def __init__(self, k=4, nin=4, kind="t1", fun="all", ridge=1., m=2., seed=1):
        self.k, self.nin, self.kind, self.fun, self.ridge, self.m, self.seed = k, nin, kind, fun, ridge, m, seed

    def _u(self, Z):
        U = umem(Z, self.C, self.m)
        if self.kind == "int":                                                 # intuitionistic: plus the hesitation
            nu = (1 - U) / (1 + 2 * U)
            U = U + (1 - U - nu)
        if self.kind == "pic":
            U = U * (1 - U * (1 - U))
        return np.clip(U, 1e-4, 1 - 1e-4)

    def _q(self, X, u):
        E = [u] if self.fun == "mu" else [u, u ** 2, np.exp(u), np.log((1 - u) / u)]
        return np.column_stack([np.ones(len(X)), X] + E)

    def fit(self, X, y):
        Z = self.pick(X, y)
        k = min(self.k, max(2, len(X) // 12))
        C, _ = fcm(np.column_stack([Z, y]), k, self.m, seed=self.seed)
        self.C = C[:, :-1]
        U = self._u(Z)
        self.n0 = X.shape[1]
        self.b, self.st = [], []
        for i in range(k):
            Q = self._q(X, U[:, i])
            a, s = Q.mean(0), Q.std(0)
            a[0], s[0] = 0, 1
            s = np.where(s > 1e-9, s, 1)
            R = (Q - a) / s
            R[:, 0] = 1
            self.b.append(solve(R, y, self.ridge if self.kind != "ols" else 1e-6, [0]))
            self.st.append((a, s))
        return self

    def predict(self, X):
        U = self._u(X[:, self.j])
        o = 0
        for i, (b, (a, s)) in enumerate(zip(self.b, self.st)):
            R = (self._q(X, U[:, i]) - a) / s
            R[:, 0] = 1
            o = o + U[:, i] * (R @ b)
        return o / U.sum(1)

    def show(self, N):
        E = ["μ"] if self.fun == "mu" else ["μ", "μ²", "exp(μ)", "ln((1−μ)/μ)"]
        return pd.DataFrame([{"Cluster": i + 1, "Constant": b[0]} | {e: b[1 + self.n0 + q] for q, e in enumerate(E)} | {"Strongest input": N[int(np.argmax(np.abs(b[1:1 + self.n0])))]} for i, b in enumerate(self.b)]), "One regression for each cluster (standardised coefficients)"


# ==================================================================== cognitive map
class Fcm(Fz):
    """High-order fuzzy cognitive map: concepts are fuzzy sets of the last values; weights by ridge regression on the inverse activation, or many random reservoirs."""

    def __init__(self, k=7, nin=4, kind="rid", ridge=1., res=30, seed=1):
        self.k, self.nin, self.kind, self.ridge, self.res, self.seed = k, nin, kind, ridge, res, seed

    def _a(self, V):
        s = (self.c[1] - self.c[0]) / 1.5
        return np.exp(-.5 * ((np.clip(V, self.c[0], self.c[-1])[..., None] - self.c) / s) ** 2)

    def fit(self, X, y):
        Z = self.pick(X, y)
        a = max(np.abs(Z).max(), np.abs(y).max())
        self.c = np.linspace(-min(a, 3.5), min(a, 3.5), self.k)
        A = self._a(Z).reshape(len(Z), -1)
        r = np.random.default_rng(self.seed)
        self.W = [r.uniform(-1, 1, (A.shape[1], A.shape[1])) for _ in range(self.res if self.kind == "res" else 0)]
        self.W = [w * .5 / max(np.abs(np.linalg.eigvals(w)).max(), 1e-9) for w in self.W]
        if self.kind == "res":
            H = self._h(A, X)
            self.b = solve(H, y, self.ridge, [0])
        else:
            T = np.clip(self._a(y), 1e-3, 1 - 1e-3)
            Q = np.column_stack([np.ones(len(A)), A])
            self.b = np.column_stack([solve(Q, v, self.ridge, [0]) for v in np.log(T / (1 - T)).T])
            G = self._act(A)
            self.d = solve(np.column_stack([np.ones(len(A)), G]), y, self.ridge / 10, [0])   # back to a number
        return self

    def _h(self, A, X):
        return np.column_stack([np.ones(len(A)), X] + [np.tanh(A @ w)[:, :3] for w in self.W])

    def _act(self, A):
        return 1 / (1 + np.exp(-np.clip(np.column_stack([np.ones(len(A)), A]) @ self.b, -30, 30)))

    def predict(self, X):
        A = self._a(X[:, self.j]).reshape(len(X), -1)
        return self._h(A, X) @ self.b if self.kind == "res" else np.column_stack([np.ones(len(A)), self._act(A)]) @ self.d

    def show(self, N):
        if self.kind == "res":
            return pd.DataFrame({"Reservoirs": [len(self.W)], "Concepts": [self.k * len(self.j)], "Inputs": [", ".join(N[j] for j in self.j)]}), "Randomised cognitive maps"
        w = self.b[1:].reshape(len(self.j), self.k, self.k)
        return pd.DataFrame([{"From input": N[j]} | {f"to concept {i + 1}": np.abs(w[q, :, i]).mean() for i in range(self.k)} for q, j in enumerate(self.j)]), "Mean size of the causal weights between concepts"


# ==================================================================== registration
NIN = lambda v=4, hi=12: I("nin", "Inputs of the rules", v, 1, hi, "The lags and predictors that explain most enter the premises; all of them can enter the conclusions.")
RI = F("ridge", "Penalty", 1., 0., 1e3, step=.1)
KR = lambda v=4: I("rules", "Rules", v, 2, 30)
MLO = [mlf.B("roll", "Window statistics", False, "Mean, spread, extremes and slope of the window") if q.n == "roll" else q for q in mlf.MLO]
FS = ["Make a table of lags, season and predictors.", "Choose the inputs of the rules.", "Build the fuzzy sets and the rules from the data.", "Estimate the conclusions; search the settings when asked.", "Forecast each period ahead by the chosen strategy."]
RD = {"rules": (2, 10, "int"), "nin": (1, 6, "int"), "ridge": (.01, 100, "log")}
LEARN |= {
    "fzwm": (lambda o, r, f: WangMendel(o["sets"], o["nin"], o["wt"]), {"sets": (3, 9, "int"), "nin": (1, 5, "int")}),
    "fzts": (lambda o, r, f: TSK(o["rules"], o["nin"], o["clus"], o["con"], o["est"], o["ridge"], r), RD),
    "fzanfis": (lambda o, r, f: Anf(o["rules"], o["nin"], o["part"], o["con"], o["train"], o["epochs"], o["rate"], 0., o["ridge"], r), RD),
    "fzit2": (lambda o, r, f: Anf(o["rules"], o["nin"], "scat", o["con"], o["train"], o["epochs"], o["rate"], o["fou"], o["ridge"], r), RD | {"fou": (0, .8, "lin")}),
    "fznfn": (lambda o, r, f: Neo(o["sets"], o["nin"], o["ridge"]), {"sets": (3, 12, "int"), "nin": (2, 12, "int"), "ridge": (.01, 100, "log")}),
    "fzlol": (lambda o, r, f: Lolimot(o["rules"], o["nin"], o["smooth"], o["ridge"]), RD | {"smooth": (.15, .8, "lin")}),
    "fzevol": (lambda o, r, f: Evolve(o["kind"], o["radius"], o["nin"], o["forget"], o["rules"]), {"radius": (.2, 2, "lin"), "nin": (1, 6, "int"), "forget": (.95, 1, "lin")}),
    "fzfrf": (lambda o, r, f: Frf(o["rules"], o["nin"], o["kind"], o["fun"], o["ridge"], o["fuzz"], r), RD),
    "fzfcm": (lambda o, r, f: Fcm(o["sets"], o["nin"], o["kind"], o["ridge"], o["res"], r), {"sets": (3, 12, "int"), "nin": (1, 8, "int"), "ridge": (.01, 100, "log")}),
}
TRN = {"hyb": "Hybrid: least squares and gradient (Jang)", "bp": "Back-propagation", "no": "None: clusters and least squares", "pso": "Particle swarm", "ga": "Genetic algorithm", "de": "Differential evolution", "gwo": "Grey wolf", "woa": "Whale optimisation", "ssa": "Sparrow search"}
CON = {"lin": "Linear (first order)", "con": "Constant (zero order)", "wav": "Linear and wavelets (fuzzy wavelet network)"}
EP = [S("train", "Learning", TRN), I("epochs", "Rounds of learning", 60, 5, 1000, quick=30, deep=200, step=5), F("rate", "Learning rate", .03, .001, .5, step=.01)]
kw = dict(fam="fuz", mlo=MLO, steps=FS)
SETS = lambda v: I("sets", "Fuzzy sets for each input", v, 2, 25)

ml("fzwm", "Wang and Mendel: rules read off the data", [SETS(5), NIN(3, 6), S("wt", "Rules with the same premise", {"mean": "Mean by degree", "max": "The strongest case stays (first paper)"})], "Wang and Mendel (1992)", "frbs", "Every case of the past becomes an “if … then” rule", "When you want rules that can be read.", "if x₁ is A₁ and x₂ is A₂ then y is B", slow=0, sens=("sets", [3, 5, 7]), **kw)
ml("fzts", "Takagi and Sugeno rules from clusters", [KR(3), NIN(), S("clus", "Clusters", {"fcm": "Fuzzy c-means", "gk": "Ellipses (Gustafson and Kessel type)", "sub": "Subtractive (Chiu)"}), S("con", "Conclusions", {k: CON[k] for k in ("lin", "con")}), S("est", "Least squares", {"loc": "For each rule", "glo": "For all rules together"}), RI], "Takagi and Sugeno (1985); Gustafson and Kessel (1979); Chiu (1994)", "frbs, MATLAB genfis", "Clusters give the premises, regressions the conclusions", "Gradual change between a few situations.", "ŷ = Σ w_k(x)(a_k + b_k'x)", slow=0, sens=("rules", [2, 3, 5]), **kw)
ml("fzanfis", "ANFIS: adaptive neuro-fuzzy inference", [KR(3), NIN(3), S("part", "Rules", {"scat": "From clusters: few rules", "grid": "Grid: all combinations of the sets"}), S("con", "Conclusions", CON)] + EP + [RI], "Jang (1993); Abiyev and Kaynak (2008)", "MATLAB anfis, frbs", "A network that learns the shape of the fuzzy sets and the conclusions of the rules", "The standard neuro-fuzzy model; also trained by swarms and evolution.", "layers: μ → w = Πμ → w̄ → w̄f → Σ", slow=1, sens=("rules", [2, 3, 4]), **kw)
ml("fzit2", "Interval type-2 neuro-fuzzy system", [KR(3), NIN(3), F("fou", "Width of the footprint", .3, 0., .9, "0: ordinary sets", step=.05), S("con", "Conclusions", CON)] + EP + [RI], "Karnik and Mendel (2001); Nie and Tan (2008); Biglarbegian, Melek and Mendel (2010)", "MATLAB Fuzzy Logic Toolbox", "ANFIS whose memberships are bands", "Noisy inputs.", "w̄ = (w̲/Σw̲ + w̅/Σw̅)/2", slow=1, sens=("fou", [0., .3, .6]), **kw)
ml("fznfn", "Neo-fuzzy neuron", [SETS(5), NIN(8, 40), RI], "Yamakawa, Uchino, Miki and Kusanagi (1992)", "", "Each input has its own fuzzy curve; the effects add up", "Many inputs, fast learning, effects that can be drawn.", "ŷ = Σ_i Σ_j μ_ij(x_i) w_ij", slow=0, sens=("sets", [3, 5, 9]), **kw)
ml("fzlol", "Local linear neuro-fuzzy tree (LOLIMOT)", [KR(8), NIN(5), F("smooth", "Smoothness of the borders", .33, .05, 2., step=.05), RI], "Nelles (2001)", "MATLAB LMN-Tool", "Splits the input space where the error is largest and puts a linear model in each part", "Nonlinear dynamics without a chosen number of regimes.", "ŷ = Σ Φ_i(x)(b_i0 + b_i'x)", slow=0, sens=("rules", [2, 5, 10]), **kw)
ml("fzevol", "Evolving fuzzy systems (eTS, DENFIS)", [S("kind", "System", {"ets": "eTS: potentials", "den": "DENFIS: evolving clusters"}), F("radius", "Radius of a rule", .6, .1, 3., step=.1), I("rules", "Most rules", 12, 2, 60), NIN(), F("forget", "Forgetting", .99, .9, 1., "1: nothing is forgotten.", step=.005)], "Angelov and Filev (2004); Kasabov and Song (2002)", "frbs (DENFIS)", "Rules are born and updated as the data arrive", "Long series whose dynamics change.", "RLS with forgetting λ", slow=1, sens=("radius", [.3, .6, 1.2]), **kw)
ml("fzfrf", "Fuzzy regression functions", [KR(4), NIN(), S("kind", "Version", {"t1": "Type-1, ridge", "ols": "Type-1, least squares (first paper)", "int": "Intuitionistic", "pic": "Picture fuzzy"}), S("fun", "Functions of the membership", {"all": "μ, μ², exp μ, ln((1−μ)/μ)", "mu": "Only μ"}), F("fuzz", "Fuzziness", 2., 1.1, 4., step=.1), RI], "Turksen (2008); Bas, Egrioglu, Yolcu and Grosan (2019); Egrioglu, Bas and Yolcu (2019)", "", "No rules: one regression for each fuzzy cluster, with the membership as an input", "A strong and simple fuzzy forecaster.", "ŷ = Σ μ_k (b_k0 + b_k'x + c_k'g(μ_k)) / Σ μ_k", slow=0, sens=("rules", [2, 4, 6]), **kw)
ml("fzfcm", "Fuzzy cognitive maps", [S("kind", "Learning", {"rid": "Ridge regression", "res": "Randomised reservoirs (R-HFCM)"}), SETS(7), NIN(4), RI, I("res", "Reservoirs", 30, 2, 300)], "Kosko (1986); Stach, Kurgan and Pedrycz (2008); Orang, Silva, Silva and Guimarães (2020)", "pyFTS", "Fuzzy sets are concepts that influence each other through causal weights", "Nonlinear dynamics; the weights can be read as a map.", "a_j(t+1) = f(Σ w_ij a_i(t) + …)", slow=0, sens=("sets", [4, 7, 10]), **kw)


def member(m, N):
    """Membership functions of the first inputs, and the course of the learning."""
    pt, g = [], np.linspace(-3, 3, 241)
    C, s = getattr(m, "C", None), getattr(m, "s", None)
    for q, j in enumerate(m.j[:3]):
        if isinstance(m, Anf) and m.part == "grid":
            D = {f"Set {i + 1}": np.exp(-.5 * ((g - C[q, i]) / s[q, i]) ** 2) for i in range(m.k)}
        elif isinstance(m, (Anf, TSK)):
            D = {f"Rule {i + 1}": np.exp(-.5 * ((g - C[i, q]) / s[i, q]) ** 2) for i in range(min(len(C), 8))}
        elif isinstance(m, (WangMendel, Neo)):
            D = {f"Set {i + 1}": np.maximum(0, 1 - np.abs(np.clip(g, C[q, 0], C[q, -1]) - C[q, i]) / m.w[q]) for i in range(min(m.k, 10))}
        else:
            break
        pt.append(("curves", g, D, f"Fuzzy sets of the input: {N[j]}", "Membership", "Standard deviations"))
    h = getattr(m, "hist", None)
    if h and len(h) > 2:
        x = np.arange(1, len(h) + 1, dtype=float)
        pt.append(("curves", x, {"Learned part": np.sqrt([a for a, _ in h]), "Last fifth": np.sqrt([b for _, b in h])}, "Course of the learning", "RMSE, std. deviations", "Regions" if isinstance(m, Lolimot) else "Steps recorded"))
    return pt
