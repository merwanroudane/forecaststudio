"""Wavelets for time series: continuous transform, coherence of two or many series, synchrosqueezing, maximal overlap transform and its statistics, denoising, packets, scaling.

Conventions follow the usual signal-processing ones: analytic wavelets with peak value two (a sine of amplitude one has modulus one), ten or more voices per octave, reflection at the ends.
References: Torrence and Compo (1998), Lilly and Olhede (2012), Grinsted, Moore and Jevrejeva (2004), Daubechies, Lu and Wu (2011), Percival and Walden (2000), Whitcher, Guttorp and Percival (2000), Fernandez-Macho (2012, 2018)."""
import math
import numpy as np
import pywt
from scipy import special, stats
from .base import ModelError
from .nbx import jit

WAV = {"morse": "Morse (3, 60)", "amor": "Morlet", "bump": "Bump"}


# ================================================================ continuous transform
def _hat(w, so, ga=3., be=20.):
    """Fourier transform of the wavelet at scale times frequency."""
    pos = so > 0
    if w == "amor":
        return np.where(pos, 2 * np.exp(-.5 * (so - 6) ** 2), 0)
    if w == "bump":
        v = (so - 5) / .6
        with np.errstate(all="ignore"):
            r = np.where(np.abs(v) < 1 - 1e-15, 2 * np.exp(1 - 1 / (1 - v ** 2)), 0)
        return np.nan_to_num(r)
    f = (be / ga) ** (1 / ga)
    with np.errstate(all="ignore"):
        r = 2 * np.exp(be * (np.log(np.where(pos, so, 1)) - np.log(f)) - np.where(pos, so, 0) ** ga + f ** ga)
    return np.where(pos, r, 0)


def center(w, ga=3., be=20.):
    """Peak frequency and standard deviation in time of the wavelet."""
    if w == "amor":
        return 6., math.sqrt(2)
    if w == "bump":
        return 5., 5.847705
    n, d = 2 ** 14, .02
    om = 2 * np.pi * np.fft.fftfreq(n, d)
    psi = np.fft.ifft(_hat(w, om, ga, be))
    t = np.fft.fftfreq(n, 1 / (n * d))
    p = np.abs(psi) ** 2
    return (be / ga) ** (1 / ga), (be / ga) ** (1 / ga) * math.sqrt(np.sum(t ** 2 * p) / p.sum())


class Bank:
    """Filters for a sample length; f in cycles per period, coi in periods."""

    def __init__(self, n, w="morse", nv=10, lo=None, hi=None, ga=3., tb=60.):
        be = tb / ga
        self.n, self.w, self.nv = n, w, nv
        cf, sd = center(w, ga, be)
        so = np.linspace(cf, cf * 6, 200001)
        cut = .5 if w == "morse" else .1
        h = _hat(w, so, ga, be)
        s0 = so[np.flatnonzero(h >= 2 * cut)[-1]] / np.pi
        s1 = n / (2 * sd)
        if hi:
            s1 = min(s1, hi * cf / (2 * np.pi))
        if lo:
            s0 = max(s0, lo * cf / (2 * np.pi))
        m = int(math.floor(max(math.log2(s1 / s0), 1 / nv) * nv + 1e-9))
        self.s = s0 * 2 ** (np.arange(m + 1) / nv)
        self.f = cf / (2 * np.pi) / self.s
        self.per = 1 / self.f
        self.pad = n // 2
        om = 2 * np.pi * np.fft.fftfreq(n + 2 * self.pad)
        om[len(om) // 2] = abs(om[len(om) // 2]) if len(om) % 2 == 0 else om[len(om) // 2]
        self.om = om
        self.H = _hat(w, self.s[:, None] * om, ga, be)
        k = np.r_[np.arange(1, (n + 1) // 2 + 1), np.arange(n // 2, 0, -1)]
        self.coi = (2 * np.pi / cf) / sd * k
        self.ff, self.sd = 2 * np.pi / cf, sd

    def wt(self, x):
        """Coefficients (scale, time); x may have leading dimensions."""
        p = self.pad
        y = np.concatenate([x[..., :p][..., ::-1], x, x[..., ::-1][..., :p]], -1)
        return np.fft.ifft(np.fft.fft(y)[..., None, :] * self.H)[..., p:p + self.n]

    def inside(self):
        """Points free of the effect of the ends."""
        return self.per[:, None] <= self.coi[None]

    def inverse(self, W, keep=None):
        """Series rebuilt from the chosen scales (single integral)."""
        g = np.ones(len(self.s), bool) if keep is None else keep
        so = np.exp(np.linspace(-8, 5, 4000))
        C = np.trapezoid(_hat(self.w, so), np.log(so))
        return 2 / C * W[g].real.sum(0) * math.log(2) / self.nv


def ar1(x):
    x = x - x.mean()
    r = float(np.clip((x[:-1] @ x[1:]) / (x[:-1] @ x[:-1]), -.99, .99))
    return r, float(np.std(x[1:] - r * x[:-1]))


def surrogates(x, B, rng):
    """B series with the first autocorrelation and the variance of x."""
    r, s = ar1(x)
    n = len(x)
    e = rng.standard_normal((B, n + 50)) * s
    from scipy.signal import lfilter
    return lfilter([1], [1, -r], e, axis=1)[:, 50:]


def background(K, x):
    """Expected power of red noise at each scale."""
    r, s = ar1(x)
    P = s ** 2 / (1 - 2 * r * np.cos(K.om) + r * r)
    return (K.H ** 2 @ P) / len(K.om)


def power(x, K, bands, B=200, seed=1, level=.95):
    """Transform of one series with the red-noise limits: point by point, average over time, average over the periods of each band."""
    x = x - x.mean()
    W = K.wt(x)
    P = np.abs(W) ** 2
    bg = background(K, x)
    ok = K.inside()
    av = lambda Q: np.where(ok, Q, 0).sum(-1) / np.maximum(ok.sum(-1), 1)
    rng = np.random.default_rng(seed)
    G, S = [], []
    for b in range(0, B, 50):
        Q = np.abs(K.wt(surrogates(x, min(50, B - b), rng))) ** 2
        G.append(av(Q))
        S.append(np.stack([Q[:, (K.per >= l) & (K.per < h)].mean(1) for l, h in bands], 1))
    G, S = np.concatenate(G), np.concatenate(S)
    nb = lambda Q: np.stack([Q[(K.per >= l) & (K.per < h)].mean(0) for l, h in bands])
    return dict(W=W, P=P, bg=bg, lim=bg * stats.chi2.ppf(level, 2) / 2, glob=av(P), glim=np.quantile(G, level, axis=0), p=(1 + (G >= av(P)).sum(0)) / (B + 1), band=nb(P), blim=np.quantile(S, level, axis=(0, 2)), ok=ok, ar=ar1(x)[0],
                parts=np.array([K.inverse(W, (K.per >= l) & (K.per < h)) for l, h in bands]), x=x)


# ================================================================ synchrosqueezing and ridges
def squeeze(x, w="amor", nv=32):
    """Synchrosqueezed transform: the energy of each point is moved to its instantaneous frequency."""
    n = len(x)
    K = Bank(n, w if w != "morse" else "amor", nv, hi=2. * n)
    x = x - x.mean()
    W = K.wt(x)
    H = K.H
    K.H = H * 1j * K.om
    D = K.wt(x)
    K.H = H
    nb = len(K.s)
    fr = np.exp(np.linspace(math.log(1 / n), math.log(.5), nb))
    with np.errstate(all="ignore"):
        om = np.abs((D / W).imag) / (2 * np.pi)
        j = np.round((np.log(om) - math.log(fr[0])) / (math.log(fr[-1]) - math.log(fr[0])) * (nb - 1))
    ok = (np.abs(W) > 1e-8 * np.abs(W).max()) & np.isfinite(j) & (j >= 0) & (j < nb)
    T = np.zeros((nb, n), complex)
    a, t = np.nonzero(ok)
    np.add.at(T, (j[a, t].astype(int), t), W[a, t] * math.log(2) / nv)
    so = np.exp(np.linspace(-8, 5, 4000))
    C = np.trapezoid(_hat(K.w, so), np.log(so))
    return T * 2 / C, fr


@jit
def _ridge(E, pen):
    m, n = E.shape
    V = np.empty((m, n))
    B = np.zeros((m, n), np.int64)
    V[:, 0] = E[:, 0]
    for t in range(1, n):
        for i in range(m):
            best, a = -1e300, 0
            for j in range(max(0, i - 25), min(m, i + 26)):
                v = V[j, t - 1] - pen * (i - j) ** 2
                if v > best:
                    best, a = v, j
            V[i, t] = best + E[i, t]
            B[i, t] = a
    r = np.empty(n, np.int64)
    r[-1] = np.argmax(V[:, -1])
    for t in range(n - 1, 0, -1):
        r[t - 1] = B[r[t], t]
    return r


def ridges(T, pen=.02, k=1, width=4):
    """The strongest smooth paths of the modulus, one after the other."""
    A = np.abs(T).copy()
    out = []
    for _ in range(k):
        E = np.log(A + 1e-8 * np.abs(T).max())
        r = _ridge(np.ascontiguousarray(E), pen)
        out.append(r)
        for t in range(A.shape[1]):
            A[max(0, r[t] - width):r[t] + width + 1, t] = 0
    return np.array(out)


# ================================================================ coherence
class Smooth:
    """Gaussian in time (one scale wide) and a moving average over the scales."""

    def __init__(self, K, ns=None):
        n, m = K.n, len(K.s)
        self.n, self.N = n, 2 ** int(math.ceil(math.log2(n)))
        om = 2 * np.pi * np.fft.fftfreq(self.N)
        self.F = np.exp(-.5 * (K.s[:, None] * om) ** 2)
        self.ns = ns = min(m // 2, ns or K.nv)
        self.C = np.zeros((m, m))
        for i in range(m):
            a = i - (ns - 1) // 2 if ns % 2 else i - ns // 2 + 1
            a = i + ns // 2 - ns + 1
            self.C[i, max(a, 0):min(a + ns, m)] = 1 / ns

    def __call__(self, Z):
        S = np.fft.ifft(np.fft.fft(Z, self.N) * self.F)[..., :self.n]
        S = S if np.iscomplexobj(Z) else S.real
        return np.matmul(self.C, S)


def spectra(X, K, S):
    """Smoothed spectral matrix (scale, time, series, series) and the transforms. X: (..., series, time)."""
    W = K.wt(X)
    k = X.shape[-2]
    M = np.empty(X.shape[:-2] + (len(K.s), K.n, k, k), complex)
    for i in range(k):
        for j in range(i, k):
            M[..., i, j] = S(W[..., i, :, :] * W[..., j, :, :].conj())
            if i != j:
                M[..., j, i] = M[..., i, j].conj()
    return M, W


def coherence(M, i=0, j=1):
    return np.clip(np.abs(M[..., i, j]) ** 2 / (M[..., i, i].real * M[..., j, j].real), 0, 1)


def _inv(M):
    """Inverse after scaling the diagonal to one, with a small ridge for the points where the matrix is singular."""
    k = M.shape[-1]
    d = np.sqrt(np.maximum(np.einsum("...ii->...i", M).real, 1e-300))
    R = M / (d[..., :, None] * d[..., None, :])
    return np.linalg.inv(R + 1e-9 * np.eye(k))


def partial(M, i=0, j=1, P=None):
    """Squared partial coherence of i and j given the other series, and its phase."""
    P = _inv(M) if P is None else P
    r = np.abs(P[..., i, j]) ** 2 / (P[..., i, i].real * P[..., j, j].real)
    return np.clip(r, 0, 1), np.angle(-P[..., i, j])


def multiple(M, i=0, P=None):
    """Share of series i explained by all the others."""
    return np.clip(1 - 1 / (_inv(M) if P is None else P)[..., i, i].real, 0, 1)


def limits(X, K, S, B=200, seed=1, level=.95, cb=None):
    """Values exceeded in 1 - level of the cases by independent red noises, at each scale: simple, partial, multiple coherence."""
    rng = np.random.default_rng(seed)
    ok = K.inside()
    few = ok.sum(1) < 5
    k = len(X)
    A = [[] for _ in range(3)]
    step = max(1, min(20, int(4e6 / (len(K.s) * K.n * k * k)) + 1))
    for b in range(0, B, step):
        Y = np.stack([surrogates(x, min(step, B - b), rng) for x in X], 1)
        M, _ = spectra(Y, K, S)
        A[0].append(coherence(M))
        if k > 2:
            P = _inv(M)
            A[1].append(partial(M, P=P)[0])
            A[2].append(multiple(M, P=P))
        if cb:
            cb(b / B)
    out = []
    for a in A:
        if not a:
            out.append(None)
            continue
        a = np.concatenate(a)
        q = np.array([np.quantile(a[:, s] if few[s] else a[:, s][:, ok[s]], level) for s in range(len(K.s))])
        out.append(q)
    return out


def rua(M, i=0, j=1):
    """Signed coherence in [-1, 1] (Rua 2010)."""
    return M[..., i, j].real / np.sqrt(M[..., i, i].real * M[..., j, j].real)


def causal(W, S, i=0, j=1):
    """Correlation counted only where the phase says that i leads j, or that j leads i, with the sign of the link (Olayeni 2016)."""
    X = W[i] * W[j].conj()
    ph = np.angle(X)
    d = np.sqrt(S(np.abs(W[i]) ** 2) * S(np.abs(W[j]) ** 2))
    ij = ((ph > 0) & (ph < np.pi / 2)) | ((ph > -np.pi) & (ph < -np.pi / 2))
    return tuple(S(X.real * g) / d for g in (ij, ~ij))


def bandphase(M, C, K, bands, i=0, j=1, inside=True):
    """Average coherence, phase and lead over the periods of a band at each date. Lead > 0: series i moves first."""
    ok = K.inside() if inside else np.ones(C.shape, bool)
    out = []
    for l, h in bands:
        g = (K.per >= l) & (K.per < h)
        w = np.where(ok, C, 0)[g]
        n = np.where(ok, 1, 0)[g].sum(0)
        z = (w * np.exp(1j * np.angle(M[g][..., i, j]))).sum(0)
        full = n >= max(1, g.sum() / 2)
        with np.errstate(all="ignore"):
            c = np.where(full, w.sum(0) / n, np.nan)
        a = np.where(full, np.angle(z), np.nan)
        pm = math.sqrt(max(l, K.per[g].min()) * min(h, K.per[g].max())) if g.any() else np.nan
        out.append((c, a, a / (2 * np.pi) * pm))
    return np.array(out)


# ================================================================ maximal overlap transform
FAM = {"sym4": "Symlet 4 (LA8)", "haar": "Haar", "db2": "Daubechies 2 (D4)", "db3": "Daubechies 3 (D6)", "db4": "Daubechies 4 (D8)", "sym5": "Symlet 5", "sym8": "Symlet 8 (LA16)", "coif1": "Coiflet 1", "coif2": "Coiflet 2", "fk8": "Fejér-Korovkin 8"}
_FK8 = np.array([.34923811186380005, .78268362038406536, .47526513507947105, -.099683328450573219, -.15997809743403008, .043106668106516199, .042581631677581819, -.019000178853735897])


def filters(w):
    """Scaling and wavelet filters divided by the square root of two."""
    g = _FK8 if w == "fk8" else np.asarray(pywt.Wavelet(w).rec_lo)
    g = g / math.sqrt(2)
    L = len(g)
    return g, np.array([(-1) ** l * g[L - 1 - l] for l in range(L)])


def maxlevel(n, w):
    L = len(filters(w)[0])
    return max(1, int(math.floor(math.log2((n - 1) / (L - 1) + 1))))


def modwt(X, w="sym4", J=5):
    """Coefficients W_1..W_J, V_J: (level, time, series)."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    g, h = filters(w)
    V, out, t = X, [], np.arange(len(X))
    for j in range(J):
        ix = (t[:, None] - 2 ** j * np.arange(len(g))) % len(X)
        out.append(np.einsum("tlk,l->tk", V[ix], h))
        V = np.einsum("tlk,l->tk", V[ix], g)
    return np.array(out + [V])


def imodwt(C, w):
    """Series from the coefficients."""
    g, h = filters(w)
    V, t = C[-1], np.arange(C.shape[1])
    for j in range(len(C) - 2, -1, -1):
        ix = (t[:, None] + 2 ** j * np.arange(len(g))) % C.shape[1]
        V = np.einsum("tlk,l->tk", V[ix], g) + np.einsum("tlk,l->tk", C[j][ix], h)
    return V


def mra(C, w):
    """Details and smooth of the coefficients; they add up to the series."""
    out = []
    for j in range(len(C)):
        Z = np.zeros_like(C)
        Z[j] = C[j]
        out.append(imodwt(Z, w))
    return np.array(out)


def clean(C, w, J):
    """Coefficients that do not use both ends of the sample: one array per level."""
    L = len(filters(w)[0])
    out = []
    for j in range(len(C)):
        q = min(j + 1, J)
        out.append(C[j][(2 ** q - 1) * (L - 1):])
    return out


def wvar(C, w, J, level=.95, kind="chi"):
    """Variance of each series at each scale, with intervals: (level, series, (value, low, high))."""
    a, out = (1 - level) / 2, []
    N = C.shape[1]
    for j, c in enumerate(clean(C, w, J)):
        M = len(c)
        c = c - c.mean(0)
        v = (c ** 2).mean(0)
        if kind == "chi":
            e = max(M / 2 ** min(j + 1, J), 1)
            lo, hi = e * v / stats.chi2.ppf(1 - a, e), e * v / stats.chi2.ppf(a, e)
        else:
            s = np.array([_long(x ** 2 - m) for x, m in zip(c.T, v)])
            z = stats.norm.ppf(1 - a)
            lo, hi = v - z * np.sqrt(s / M), v + z * np.sqrt(s / M)
        out.append(np.column_stack([v, lo, hi]))
    return np.array(out)


def _long(u):
    n = len(u)
    L = int(4 * (n / 100) ** (2 / 9)) + 1
    return max(u @ u / n + 2 * sum((1 - l / (L + 1)) * (u[l:] @ u[:-l]) / n for l in range(1, min(L + 1, n - 1))), 1e-300)


def fisher(r, M, level=.95):
    """Interval of a correlation from M coefficients, of which M is counted as the number of independent ones."""
    s = 1 / np.sqrt(np.maximum(M - 3, 1e-9))
    z = stats.norm.ppf(.5 + level / 2)
    a = np.arctanh(np.clip(r, -.999999, .999999))
    return np.tanh(a - z * s), np.tanh(a + z * s), 2 * stats.norm.sf(np.abs(a) / s)


def wcor(C, w, J, level=.95):
    """Correlation matrix at each scale, and the number of coefficients behind the intervals."""
    out = []
    N = C.shape[1]
    for j, c in enumerate(clean(C, w, J)):
        n = N // 2 ** min(j + 1, J)
        if len(c) < 3:
            out.append((np.full((c.shape[1],) * 2, np.nan), n))
            continue
        d = c - c.mean(0) if j == J else c
        S = d.T @ d
        s = np.sqrt(np.diag(S))
        out.append((S / np.outer(s, s), n))
    return out


def wccf(C, w, J, i, k, H):
    """Cross-correlation at each scale for the leads and lags -H..H: r(h) = cor(x_i(t), x_k(t + h)). h > 0: i moves first."""
    out = []
    for j, c in enumerate(clean(C, w, J)):
        a, b = c[:, i], c[:, k]
        if j == J:
            a, b = a - a.mean(), b - b.mean()
        n = len(a)
        d = math.sqrt((a @ a) * (b @ b)) if n else np.nan
        out.append([(a[:n - h] @ b[h:] if h >= 0 else a[-h:] @ b[:n + h]) / d if abs(h) < n - 2 else np.nan for h in range(-H, H + 1)])
    return np.array(out)


def multi(R):
    """Multiple correlation of the best explained series, and which one it is (Fernandez-Macho 2012)."""
    if not np.isfinite(R).all():
        return np.nan, 0
    P = np.diag(np.linalg.inv(R + 1e-10 * np.eye(len(R))))
    k = int(np.argmax(P))
    return math.sqrt(max(1 - 1 / P[k], 0)), k


def multiccf(C, w, J, H):
    """Multiple cross-correlation: the best explained series leads or lags the combination of the others."""
    out, who = [], []
    for j, c in enumerate(clean(C, w, J)):
        R = np.corrcoef(c.T) if len(c) > c.shape[1] + 2 else np.full((c.shape[1],) * 2, np.nan)
        _, k = multi(R)
        who.append(k)
        r = []
        for h in range(-H, H + 1):
            o = [a for a in range(c.shape[1]) if a != k]
            n = len(c)
            if n - abs(h) < len(o) + 5 or not np.isfinite(R).all():
                r.append(np.nan)
                continue
            y = c[max(0, h):n + min(0, h), k]
            X = c[max(0, -h):n - max(0, h)][:, o]
            X, y = X - X.mean(0), y - y.mean()
            e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
            r.append(math.sqrt(max(1 - e @ e / (y @ y), 0)))
        out.append(r)
    return np.array(out), who


def local(C, w, J, win, multiple=False):
    """Correlation (two series) or multiple correlation around each date, Gaussian window with standard deviation win / 4 periods, at each scale."""
    n, k = C.shape[1:]
    t = np.arange(n)
    G = np.exp(-.5 * ((t[:, None] - t) / (win / 4)) ** 2)
    G /= G.sum(1, keepdims=True)
    D = mra(C, w)
    out, ne = [], []
    for j in range(len(C)):
        d = D[j]
        m = G @ d
        S = np.einsum("st,ti,tj->sij", G, d, d) - m[:, :, None] * m[:, None, :]
        s = np.sqrt(np.maximum(np.einsum("tii->ti", S), 1e-300))
        R = S / (s[:, :, None] * s[:, None, :])
        if multiple:
            P = np.einsum("tii->ti", np.linalg.inv(R + 1e-8 * np.eye(k)))
            out.append(np.sqrt(np.maximum(1 - 1 / P.max(1), 0)))
        else:
            out.append(R[:, 0, 1])
        ne.append(1 / (G ** 2).sum(1) / 2 ** min(j + 1, J))
    return np.array(out), np.array(ne)


def homog(C, w, J):
    """Is the variance at each scale constant? Cumulated squares of every 2^j-th coefficient (Whitcher et al. 2002): statistic, p-value, position."""
    out = []
    for j, c in enumerate(clean(C, w, J)[:J]):
        r = []
        for x in c.T:
            u = x[::2 ** (j + 1)] ** 2
            M = len(u)
            if M < 8:
                r.append((np.nan, np.nan, 0, np.zeros(1)))
                continue
            P = np.cumsum(u) / u.sum()
            k = np.arange(1, M)
            D = max(np.max(k / (M - 1) - P[:-1]), np.max(P[:-1] - (k - 1) / (M - 1)))
            q = np.cumsum(x ** 2) / (x @ x) - np.arange(1, len(x) + 1) / len(x)
            r.append((D, float(stats.kstwobign.sf(D * math.sqrt(M / 2))), int(np.argmax(np.abs(q))) + C.shape[1] - len(x), q))
        out.append(r)
    return out


# ================================================================ denoising, packets
THR = {"bayes": "Empirical Bayes, Cauchy prior", "univ": "Universal", "sure": "SURE", "mini": "Minimax", "fdr": "False discovery rate", "block": "Block James-Stein"}


def _shr(d, t, rule):
    if rule == "hard":
        return d * (np.abs(d) > t)
    if rule == "garrote":
        with np.errstate(all="ignore"):
            return np.where(np.abs(d) > t, d - t * t / d, 0)
    return np.sign(d) * np.maximum(np.abs(d) - t, 0)


def _bcau(x):
    f = stats.norm.pdf(x)
    with np.errstate(all="ignore"):
        return np.where(np.abs(x) < 1e-7, -.5, (stats.norm.pdf(0) / f - 1) / x ** 2 - 1)


def bayes(x):
    """Posterior median with a mixture of a point at zero and a quasi-Cauchy density (Johnstone and Silverman 2004, 2005). x: coefficients over the noise."""
    n = len(x)
    x0 = np.clip(x, -37, 37)
    t = math.sqrt(2 * math.log(max(n, 2)))
    lo = 1 / (1 + (stats.norm.cdf(t) - t * stats.norm.pdf(t) - .5) / (math.sqrt(math.pi / 2) * stats.norm.pdf(t) * t * t))
    b = np.minimum(_bcau(x0), 1e20)
    g = lambda w: np.sum(b / (1 + w * b))
    if g(1.) >= 0:
        w = 1.
    elif g(lo) <= 0:
        w = lo
    else:
        a, c = lo, 1.
        for _ in range(40):
            m = math.sqrt(a * c)
            a, c = (m, c) if g(m) > 0 else (a, m)
        w = math.sqrt(a * c)
    y = np.abs(x)
    q = np.minimum(y, 20)

    def h(z):
        e = q - z
        d = stats.norm.pdf(e)
        left = stats.norm.cdf(e) - q * d + (z * q - 1) * d * stats.norm.sf(z) / stats.norm.pdf(z)
        return (1 + np.exp(-q * q / 2) * (q * q * (1 / w - 1) - 1)) / 2 - left
    a, c = np.zeros(n), q.copy()
    for _ in range(50):
        m = (a + c) / 2
        s = h(m) <= 0
        a, c = np.where(s, m, a), np.where(s, c, m)
    r = (a + c) / 2
    r = np.where(y > 20, y - 2 / y, r)
    return np.sign(x) * np.where(r < 1e-7, 0, r)


def threshold(d, how, n):
    """Limit in standard deviations of the noise for the coefficients d of one level."""
    m = len(d)
    if how == "univ":
        return math.sqrt(2 * math.log(n))
    if how == "mini":
        return .3936 + .1829 * math.log2(n) if n > 32 else 0.
    if how == "sure":
        a = np.sort(d ** 2)
        r = (m - 2 * np.arange(1, m + 1) + np.cumsum(a) + np.arange(m - 1, -1, -1) * a) / m
        return math.sqrt(a[int(np.argmin(r))])
    if how == "fdr":
        a, z = np.sort(np.abs(d))[::-1], np.sort(np.abs(d - d.mean()))[::-1]
        k = np.flatnonzero(2 * stats.norm.sf(z) <= .05 * np.arange(1, m + 1) / m)
        return float(a[k[-1] if len(k) else 0])
    raise ModelError("Unknown threshold.")


def denoise(x, w="sym4", J=4, how="univ", rule="soft", bylevel=False, shifts=False):
    """Discrete transform, thresholds, back. shifts: average over all the starting points."""
    fw = "sym4" if w == "fk8" else w
    n = len(x)

    def one(v):
        c = pywt.wavedec(v, fw, "symmetric", J)
        s, nc = np.median(np.abs(c[-1])) / .6744897501960817, sum(map(len, c))
        for j in range(1, len(c)):
            d = c[j]
            q = np.median(np.abs(d)) / .6744897501960817 if bylevel else s
            if q <= 0:
                continue
            if how == "bayes":
                q = np.median(np.abs(d - np.median(d))) / .6744897501960817 if bylevel else s
                c[j] = q * bayes(d / q)
            elif how == "block":
                L = max(1, int(math.log(n)))
                e = d.copy()
                for a in range(0, len(d), L):
                    b = d[a:a + L]
                    e[a:a + L] = b * max(0, 1 - 4.50524 * len(b) * q * q / max(b @ b, 1e-300))
                c[j] = e
            else:
                c[j] = _shr(d, q * threshold(d / q, how, nc), rule)
        return pywt.waverec(c, fw, "symmetric")[:len(v)], s
    if not shifts:
        return one(x)
    r = [one(np.r_[x[k:], x[::-1][:k]] if k else x) for k in range(0, min(2 ** J, n // 4))]
    S, N = np.zeros(n), np.zeros(n)
    for k, (v, _) in enumerate(r):
        S[k:] += v[:n - k]
        N[k:] += 1
    return S / N, r[0][1]


def packets(x, w="fk8", J=4):
    """Maximal overlap packets in order of frequency: details (band, time), centre frequencies, share of the energy."""
    g, h = filters(w)
    n = len(x)
    t = np.arange(n)
    N = [np.asarray(x, float)]
    for j in range(J):
        ix = (t[:, None] - 2 ** j * np.arange(len(g))) % n
        M = []
        for b, v in enumerate(N):
            a = [v[ix] @ g, v[ix] @ h]
            M += a if b % 2 == 0 else a[::-1]
        N = M
    N = np.array(N)
    E = (N ** 2).sum(1)
    return N, (np.arange(2 ** J) + .5) / 2 ** (J + 1), E / E.sum()


# ================================================================ scaling
def dfa(x, q=(2,), deg=1, smin=8, smax=None, m=18):
    """Fluctuation functions of the cumulated series: scales, F(scale, q)."""
    n = len(x)
    y = np.cumsum(x - x.mean())
    s = np.unique(np.geomspace(smin, smax or n // 4, m).round().astype(int))
    F = np.empty((len(s), len(q)))
    for a, l in enumerate(s):
        k = n // l
        Y = np.concatenate([y[:k * l].reshape(k, l), y[n - k * l:].reshape(k, l)])
        T = np.vander(np.arange(l) / l, deg + 1)
        e = Y - Y @ T @ np.linalg.pinv(T)
        v = np.maximum((e ** 2).mean(1), 1e-300)
        for b, p in enumerate(q):
            F[a, b] = np.exp(.5 * np.log(v).mean()) if abs(p) < 1e-9 else np.mean(v ** (p / 2)) ** (1 / p)
    return s, F


def multifractal(x, qs, deg=1):
    """Generalised Hurst exponents, scaling exponents and the spectrum of singularities."""
    s, F = dfa(x, qs, deg)
    X = np.column_stack([np.ones(len(s)), np.log2(s)])
    Y = np.log2(F)
    b = np.linalg.lstsq(X, Y, rcond=None)[0]
    e = Y - X @ b
    se = np.sqrt((e ** 2).sum(0) / (len(s) - 2) * np.linalg.inv(X.T @ X)[1, 1])
    h = b[1]
    tau = np.asarray(qs) * h - 1
    al = np.gradient(tau, qs)
    return dict(s=s, F=F, h=h, se=se, tau=tau, alpha=al, f=np.asarray(qs) * al - tau, fit=X @ b)


def slope(v, J, n, w):
    """Memory parameter d from the slope of the log variances: weighted least squares. v: (level, 3)."""
    j = np.arange(1, J + 1)
    e = np.maximum((n - (2 ** j - 1) * (len(filters(w)[0]) - 1)) / 2 ** j, 1)
    y = np.log2(v[:J, 0]) - (special.digamma(e / 2) / math.log(2) - np.log2(e / 2))
    W = 1 / (special.polygamma(1, e / 2) / math.log(2) ** 2)
    X = np.column_stack([np.ones(J), j])
    V = np.linalg.inv(X.T @ (W[:, None] * X))
    b = V @ X.T @ (W * y)
    return (b[1] + 1) / 2, math.sqrt(V[1, 1]) / 2, X @ b
