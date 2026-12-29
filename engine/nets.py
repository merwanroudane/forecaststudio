"""Neural networks for sequences, written from the published equations. One interface for all of them:
x: windows x periods x channels (channel 0 is the target), f: windows x horizons x known future predictors; output: windows x horizons x outputs.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ACT = {"relu": Fn.relu, "gelu": Fn.gelu, "silu": Fn.silu, "tanh": torch.tanh, "elu": Fn.elu, "selu": Fn.selu, "leaky": Fn.leaky_relu, "softplus": Fn.softplus}


class Act(nn.Module):
    def __init__(self, a="gelu"):
        super().__init__()
        self.a = a

    def forward(self, x):
        return ACT[self.a](x)


class Head(nn.Module):
    """From a vector to all horizons."""

    def __init__(self, c, d):
        super().__init__()
        self.c, self.l = c, nn.Linear(d, c.H * c.O)

    def forward(self, h):
        return self.l(h).view(-1, self.c.H, self.c.O)


def mlp(a, d, b, act="gelu", p=0., n=1):
    L = [nn.Linear(a, d), Act(act), nn.Dropout(p)]
    for _ in range(n - 1):
        L += [nn.Linear(d, d), Act(act), nn.Dropout(p)]
    return nn.Sequential(*L, nn.Linear(d, b))


def movavg(x, k):
    """Moving mean along time (B, L, C), ends repeated."""
    k = max(3, min(k, 2 * x.shape[1] - 1)) | 1
    y = x.transpose(1, 2)
    a = (k - 1) // 2
    y = torch.cat([y[..., :1].expand(-1, -1, a), y, y[..., -1:].expand(-1, -1, a)], -1)
    return Fn.avg_pool1d(y, k, 1).transpose(1, 2)


# ==================================================================== feed-forward
class MlpNet(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c, s.v, i = c, c.v, c.L * c.C
        d = c.d
        s.i = nn.Linear(i, d)
        s.B = nn.ModuleList([nn.Linear(d, 2 * d if c.v == "glu" else d) for _ in range(max(0, c.n - 1))])
        s.N = nn.ModuleList([nn.LayerNorm(d) for _ in s.B])
        s.dr, s.a, s.h = nn.Dropout(c.p), Act(c.act), Head(c, d * (1 + (len(s.B) if c.v == "dense" else 0)))
        s.sk = Head(c, i) if c.v == "skip" else None

    def forward(s, x, f):
        u = x.flatten(1)
        h = s.dr(s.a(s.i(u)))
        A = [h]
        for l, n in zip(s.B, s.N):
            if s.v == "glu":
                h = h + s.dr(Fn.glu(l(n(h)), -1))
            elif s.v == "res":
                h = h + s.dr(s.a(l(n(h))))
            else:
                h = s.dr(s.a(l(h)))
            A.append(h)
        o = s.h(torch.cat(A, -1) if s.v == "dense" else h)
        return o + s.sk(u) if s.sk is not None else o


class Beats(nn.Module):
    """N-BEATS: blocks explain the past, hand on what is left, and add up their forecasts."""

    def __init__(s, c):
        super().__init__()
        s.c = c
        L, H, O = c.L, c.H, c.O
        ex = L * (c.C - 1) + H * c.K if c.v == "x" else 0
        kinds = {"gen": ["g"] * 3, "int": ["t", "s"], "x": ["t", "s", "g"]}[c.v]
        s.kinds, s.B, s.th, s.gb, s.gf = [], nn.ModuleList(), nn.ModuleList(), nn.ParameterList(), nn.ParameterList()
        tb, tf = np.arange(L) / L - 1, np.arange(H) / L
        per = max(c.s if c.s > 1 else min(L, 12), 2)
        K = max(1, min(per // 2, 6))
        four = lambda t: np.array([g(2 * np.pi * k * t * L / per) for k in range(1, K + 1) for g in (np.cos, np.sin)])
        bas = {"t": (np.array([tb ** j for j in range(3)]), np.array([tf ** j for j in range(3)])), "s": (four(tb), four(tf))}
        for k in kinds:
            for _ in range(max(1, c.n)):
                q = {"t": 3, "s": 2 * K, "g": max(4, c.d // 4)}[k]
                s.kinds.append(k)
                s.B.append(nn.Sequential(nn.Linear(L + ex, c.d), nn.ReLU(), nn.Dropout(c.p), nn.Linear(c.d, c.d), nn.ReLU()))
                s.th.append(nn.Linear(c.d, q * (1 + O)))
                a, b = bas[k] if k != "g" else (np.random.default_rng(1).normal(0, .1, (q, L)), np.random.default_rng(2).normal(0, .1, (q, H)))
                s.gb.append(nn.Parameter(torch.tensor(a, dtype=torch.float32), requires_grad=k == "g"))
                s.gf.append(nn.Parameter(torch.tensor(b, dtype=torch.float32), requires_grad=k == "g"))

    def forward(s, x, f):
        r = x[..., 0]
        e = [x[..., 1:].flatten(1)] + ([f.flatten(1)] if s.c.K else []) if s.c.v == "x" else []
        o, s.parts = 0., {}
        for k, B, th, gb, gf in zip(s.kinds, s.B, s.th, s.gb, s.gf):
            t = th(B(torch.cat([r] + e, -1))).view(len(x), 1 + s.c.O, -1)
            r = r - t[:, 0] @ gb
            v = (t[:, 1:] @ gf).transpose(1, 2)
            o = o + v
            n = {"t": "Trend", "s": "Season", "g": "Generic"}[k]
            s.parts[n] = s.parts.get(n, 0.) + v[..., 0]
        return o


class Hits(nn.Module):
    """N-HiTS: each stack sees the past at another resolution and interpolates its forecast."""

    def __init__(s, c):
        super().__init__()
        s.c = c
        s.P = [p for p in (8, 4, 1) if p <= max(1, c.L // 2)]
        s.B, s.A = nn.ModuleList(), nn.ModuleList()
        s.k = [max(1, math.ceil(c.H / p)) for p in s.P]
        for p, k in zip(s.P, s.k):
            i = math.ceil(c.L / p) * c.C
            s.B.append(mlp(i, c.d, c.L + k * c.O, "relu", c.p, max(1, c.n)))

    def forward(s, x, f):
        r, o, s.parts = x.clone(), 0., {}
        for p, k, B in zip(s.P, s.k, s.B):
            z = Fn.max_pool1d(r.transpose(1, 2), p, p, ceil_mode=True).flatten(1)
            t = B(z)
            r = torch.cat([r[..., :1] - t[:, :s.c.L, None], r[..., 1:]], -1)
            v = t[:, s.c.L:].view(len(x), s.c.O, k)
            v = (Fn.interpolate(v, s.c.H, mode="linear", align_corners=False) if k > 1 else v.expand(-1, -1, s.c.H)).transpose(1, 2)
            o = o + v
            s.parts[f"Resolution {p}"] = v[..., 0]
        return o


class ResB(nn.Module):
    def __init__(s, a, d, b, p):
        super().__init__()
        s.a, s.b, s.s, s.d, s.n = nn.Linear(a, d), nn.Linear(d, b), nn.Linear(a, b), nn.Dropout(p), nn.LayerNorm(b)

    def forward(s, x):
        return s.n(s.s(x) + s.d(s.b(Fn.relu(s.a(x)))))


class Tide(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c = c
        s.q = max(4, c.d // 8)
        s.e = nn.Sequential(*[ResB(c.L * c.C + c.H * c.K if i == 0 else c.d, c.d, c.d, c.p) for i in range(c.n)])
        s.g = nn.Sequential(*[ResB(c.d, c.d, c.d if i < c.n - 1 else s.q * c.H, c.p) for i in range(c.n)])
        s.t = ResB(s.q + c.K, c.d, c.O, c.p) if c.O > 1 else mlp(s.q + c.K, c.d, c.O, "relu", c.p)
        s.l = Head(c, c.L)

    def forward(s, x, f):
        u = torch.cat([x.flatten(1), f.flatten(1)], -1) if s.c.K else x.flatten(1)
        h = s.g(s.e(u)).view(len(x), s.c.H, s.q)
        return s.t(torch.cat([h, f], -1) if s.c.K else h) + s.l(x[..., 0])


class Mixer(nn.Module):
    """TSMixer, TimeMixer, SOFTS."""

    def __init__(s, c):
        super().__init__()
        s.c, s.v = c, c.v
        L, C, d = c.L, c.C, c.d
        if c.v == "ts":
            s.T = nn.ModuleList([mlp(L, d, L, "relu", c.p) for _ in range(c.n)])
            s.F = nn.ModuleList([mlp(C, d, C, "relu", c.p) for _ in range(c.n)])
            s.N = nn.ModuleList([nn.LayerNorm(C) for _ in range(2 * c.n)])
            s.h = nn.Linear(L, c.H)
            s.o = nn.Linear(C, c.O)
        elif c.v == "time":
            s.sc = [k for k in (1, 2, 4) if L // k >= 3]
            s.Ls = [L // k for k in s.sc]
            s.i = nn.Linear(C, d)
            s.D = nn.ModuleList([nn.ModuleList([mlp(s.Ls[i], d, s.Ls[i + 1]) for i in range(len(s.sc) - 1)]) for _ in range(c.n)])
            s.U = nn.ModuleList([nn.ModuleList([mlp(s.Ls[i + 1], d, s.Ls[i]) for i in range(len(s.sc) - 1)]) for _ in range(c.n)])
            s.M = nn.ModuleList([mlp(d, d, d, "gelu", c.p) for _ in range(c.n)])
            s.P = nn.ModuleList([nn.Linear(q, c.H) for q in s.Ls])
            s.o = nn.Linear(d, c.O)
        else:
            s.i = nn.Linear(L, d)
            s.a = nn.ModuleList([mlp(d, d, d) for _ in range(c.n)])
            s.b = nn.ModuleList([mlp(2 * d, d, d, "gelu", c.p) for _ in range(c.n)])
            s.N = nn.ModuleList([nn.LayerNorm(d) for _ in range(c.n)])
            s.h = Head(c, d)

    def forward(s, x, f):
        if s.v == "ts":
            for i in range(s.c.n):
                x = x + s.T[i](s.N[2 * i](x).transpose(1, 2)).transpose(1, 2)
                x = x + s.F[i](s.N[2 * i + 1](x))
            return s.o(s.h(x.transpose(1, 2)).transpose(1, 2))
        if s.v == "time":
            X = [s.i(x if k == 1 else Fn.avg_pool1d(x.transpose(1, 2), k, k).transpose(1, 2)) for k in s.sc]
            for D, U, M in zip(s.D, s.U, s.M):
                T = [movavg(z, 5) for z in X]
                S = [z - t for z, t in zip(X, T)]
                for i, m in enumerate(D):                                      # season: fine to coarse
                    S[i + 1] = S[i + 1] + m(S[i].transpose(1, 2)).transpose(1, 2)
                for i in range(len(U) - 1, -1, -1):                            # trend: coarse to fine
                    T[i] = T[i] + U[i](T[i + 1].transpose(1, 2)).transpose(1, 2)
                X = [z + M(a + b) for z, a, b in zip(X, S, T)]
            return sum(s.o(P(z.transpose(1, 2)).transpose(1, 2)) for P, z in zip(s.P, X)) / len(X)
        h = s.i(x.transpose(1, 2))
        for a, b, n in zip(s.a, s.b, s.N):
            u = a(h)
            w = torch.softmax(u, 1)
            core = (w * u).sum(1, keepdim=True).expand_as(h)
            h = n(h + b(torch.cat([h, core], -1)))
        return s.h(h[:, 0])


class KanL(nn.Module):
    """One layer of learnable functions on the edges."""

    def __init__(s, a, b, kind, g=6):
        super().__init__()
        s.kind, s.g, s.b = kind, g, b
        k = {"spline": g + 3, "cheb": g, "rbf": g, "wav": 1, "fourier": 2 * (g // 2)}[kind]
        s.w = nn.Parameter(torch.randn(a, b, k) * .1 / math.sqrt(a))
        s.l = nn.Linear(a, b)
        s.n = nn.LayerNorm(a, elementwise_affine=False) if kind != "cheb" else nn.Identity()
        if kind == "wav":
            s.t, s.s = nn.Parameter(torch.randn(a, b) * .3), nn.Parameter(torch.ones(a, b))
        s.register_buffer("c", torch.linspace(-2, 2, g))
        h = 4. / g
        s.register_buffer("kn", torch.arange(-3, g + 4) * h - 2)

    def bas(s, x):
        if s.kind == "spline":
            x = x.clamp(-1.999, 1.999)[..., None]
            k = s.kn
            B = ((x >= k[:-1]) & (x < k[1:])).float()
            for p in range(1, 4):
                B = (x - k[:-(p + 1)]) / (k[p:-1] - k[:-(p + 1)]) * B[..., :-1] + (k[p + 1:] - x) / (k[p + 1:] - k[1:-p]) * B[..., 1:]
            return B
        if s.kind == "cheb":
            u = torch.tanh(x)
            T = [torch.ones_like(u), u]
            for _ in range(s.g - 2):
                T.append(2 * u * T[-1] - T[-2])
            return torch.stack(T, -1)
        if s.kind == "rbf":
            return torch.exp(-((x[..., None] - s.c) * (s.g - 1) / 4) ** 2)
        k = torch.arange(1, s.g // 2 + 1, device=x.device)
        return torch.cat([torch.sin(x[..., None] * k), torch.cos(x[..., None] * k)], -1)

    def forward(s, x):
        x = s.n(x)
        if s.kind == "wav":
            u = (x[..., None] - s.t) / (s.s.abs() + .1)
            return ((1 - u ** 2) * torch.exp(-u ** 2 / 2) * s.w[..., 0]).sum(-2) + s.l(x)
        return torch.einsum("...ak,abk->...b", s.bas(x), s.w) + s.l(Fn.silu(x))


class Kan(nn.Module):
    def __init__(s, c):
        super().__init__()
        d = max(4, c.d // 4)
        D = [c.L * c.C] + [d] * c.n + [c.H * c.O]
        s.c, s.B, s.p = c, nn.ModuleList([KanL(a, b, c.v, c.g) for a, b in zip(D[:-1], D[1:])]), nn.Dropout(c.p)

    def forward(s, x, f):
        h = x.flatten(1)
        for i, b in enumerate(s.B):
            h = b(h if i == 0 else s.p(h))
        return h.view(-1, s.c.H, s.c.O)


# ==================================================================== recurrent cells: step(x, state) -> state, state[0] is the output
class Cell(nn.Module):
    def __init__(s, kind, a, d):
        super().__init__()
        s.k, s.d = kind, d
        G = {"elman": 1, "ind": 1, "anti": 1, "jordan": 1, "gru": 3, "mgu": 2, "janet": 2, "lstm": 4, "peep": 4, "cifg": 3, "ln": 4, "nested": 4, "slstm": 4, "ltc": 2, "cfc": 4, "ct": 1}[kind]
        s.x = nn.Linear(a, G * d)
        s.r = nn.Linear(d, G * d, bias=False)
        if kind == "ind":
            s.u = nn.Parameter(torch.empty(d).uniform_(-.9, .9))
        if kind == "peep":
            s.pi, s.pf, s.po = (nn.Parameter(torch.zeros(d)) for _ in range(3))
        if kind == "ln":
            s.n1, s.n2 = nn.LayerNorm(4 * d), nn.LayerNorm(d)
        if kind == "nested":
            s.inn = Cell("lstm", d, d)
        if kind in ("ltc", "ct"):
            s.tau, s.A = nn.Parameter(torch.zeros(d)), nn.Parameter(torch.randn(d) * .5)
        if kind == "jordan":
            s.o, s.r = nn.Linear(d, d), nn.Linear(d, d, bias=False)

    def init(s, b, dev="cpu"):
        z = torch.zeros(b, s.d, device=dev)
        return (z, z, z, torch.ones_like(z), z) if s.k == "slstm" else (z, z, z) if s.k == "nested" else (z, z) if s.k in ("lstm", "peep", "cifg", "ln", "jordan") else (z,)

    def forward(s, x, S):
        k, h = s.k, S[0]
        if k == "ind":
            return (torch.relu(s.x(x) + s.u * h),)
        if k == "anti":
            W = s.r.weight
            return (h + .5 * torch.tanh(s.x(x) + h @ (W - W.T - .1 * torch.eye(s.d, device=x.device)).T),)
        if k == "jordan":
            v = torch.tanh(s.x(x) + s.r(S[1]))
            return v, s.o(v)
        if k in ("mgu", "gru"):
            u, w = s.x(x), s.r.weight
            if k == "mgu":
                f = torch.sigmoid(u[:, :s.d] + h @ w[:s.d].T)
                return ((1 - f) * h + f * torch.tanh(u[:, s.d:] + (f * h) @ w[s.d:].T),)
            z, r = torch.sigmoid(u[:, :2 * s.d] + h @ w[:2 * s.d].T).chunk(2, -1)
            return ((1 - z) * h + z * torch.tanh(u[:, 2 * s.d:] + (r * h) @ w[2 * s.d:].T),)
        q = s.x(x) + s.r(h)
        if k == "elman":
            return (torch.tanh(q),)
        if k == "ct":
            t = Fn.softplus(s.tau) + 1
            return (h + (torch.tanh(q) - h) / t,)
        if k == "ltc":                                                         # liquid time constants, implicit step
            g, _ = q.chunk(2, -1)
            g = torch.sigmoid(g)
            t = Fn.softplus(s.tau) + .5
            return ((h + g * s.A) / (1 + 1 / t + g),)
        if k == "cfc":                                                         # closed-form liquid cell
            a, b, g, t = q.chunk(4, -1)
            w = torch.sigmoid(-(g + t))
            return (torch.tanh(a) * w + torch.tanh(b) * (1 - w),)
        if k == "janet":
            f, z = q.chunk(2, -1)
            return (torch.sigmoid(f + 1) * h + (1 - torch.sigmoid(f)) * torch.tanh(z),)
        c = S[1]
        if k == "cifg":
            f, o, z = q.chunk(3, -1)
            f = torch.sigmoid(f + 1)
            c = f * c + (1 - f) * torch.tanh(z)
            return torch.sigmoid(o) * torch.tanh(c), c
        if k == "ln":
            q = s.n1(q)
        i, f, o, z = q.chunk(4, -1)
        if k == "slstm":                                                       # exponential gates with a normaliser and a stabiliser
            n, m, ce = S[2], S[4], S[1]
            i, f = i.clamp(max=8), f.clamp(max=8)
            m2 = torch.maximum(f + m, i)
            i2, f2 = torch.exp(i - m2), torch.exp(f + m - m2)
            ce, n = f2 * ce + i2 * torch.tanh(z), f2 * n + i2
            return torch.sigmoid(o) * ce / n.clamp(min=1e-6), ce, n, S[3], m2
        if k == "peep":
            i, f = i + s.pi * c, f + s.pf * c
        i, f = torch.sigmoid(i), torch.sigmoid(f + 1)
        if k == "nested":
            h2, c2 = s.inn(i * torch.tanh(z), (f * c, S[2]))
            return torch.sigmoid(o) * torch.tanh(h2), h2, c2
        c = f * c + i * torch.tanh(z)
        if k == "peep":
            o = o + s.po * c
        return torch.sigmoid(o) * torch.tanh(s.n2(c) if k == "ln" else c), c


class MLstm(nn.Module):
    """Matrix memory with exponential gates; whole window at once."""

    def __init__(s, a, d):
        super().__init__()
        s.q, s.k, s.v, s.i, s.f, s.o = nn.Linear(a, d), nn.Linear(a, d), nn.Linear(a, d), nn.Linear(a, 1), nn.Linear(a, 1), nn.Linear(a, d)
        s.n = nn.LayerNorm(d)

    def forward(s, x):
        q, k, v = s.q(x), s.k(x), s.v(x)
        i, lf = s.i(x)[..., 0].clamp(max=8), Fn.logsigmoid(s.f(x)[..., 0] + 2)
        cf = torch.cumsum(lf, 1)
        w = cf[:, :, None] - cf[:, None, :] + i[:, None, :]                    # weight of period j in the memory of period t
        m = torch.triu(torch.full(w.shape[1:], -1e9, device=x.device), 1)
        w = torch.softmax(w + m, -1)
        a = torch.einsum("btd,bjd->btj", q, k) / math.sqrt(q.shape[-1])
        return s.n(torch.einsum("btj,bjd->btd", w * a, v)) * torch.sigmoid(s.o(x))


class Rec(nn.Module):
    """Stacked recurrent layers over a window; the usual cells use the compiled code of torch."""

    def __init__(s, kind, a, d, n=1, bi=False, p=0., res=False, dil=False):
        super().__init__()
        s.kind, s.n, s.bi, s.res, s.dil, s.d = kind, n, bi, res, dil, d
        s.p = nn.Dropout(p)
        m = 2 if bi else 1
        N = {"elman": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}
        s.fast = kind in N and not dil
        s.R = nn.ModuleList()
        for i in range(n):
            q = a if i == 0 else d * m
            if s.fast:
                s.R.append(N[kind](q, d, batch_first=True, bidirectional=bi))
            elif kind in ("sru", "qrnn"):
                s.R.append(nn.ModuleList([Quasi(q, d, kind) for _ in range(m)]))
            elif kind == "mlstm":
                s.R.append(nn.ModuleList([MLstm(q, d) for _ in range(m)]))
            else:
                s.R.append(nn.ModuleList([Cell(kind, q, d) for _ in range(m)]))
        s.out = d * m

    def run(s, c, x, dil=1):
        if isinstance(c, (Quasi, MLstm)):
            return c(x)
        B, L = x.shape[:2]
        if dil > 1:                                                            # every dil-th period, side by side
            k = (-L) % dil
            x = torch.cat([x[:, :1].expand(-1, k, -1), x], 1) if k else x
            q = x.shape[1] // dil
            y = s.run(c, x.reshape(B, q, dil, -1).transpose(1, 2).reshape(B * dil, q, -1))
            return y.reshape(B, dil, q, -1).transpose(1, 2).reshape(B, q * dil, -1)[:, k:]
        S, o = c.init(B, x.device), []
        for t in x.unbind(1):
            S = c(t, S)
            o.append(S[0])
        return torch.stack(o, 1)

    def forward(s, x):
        for i, r in enumerate(s.R):
            if s.fast:
                y = r(x)[0]
            else:
                k = 2 ** i if s.dil else 1
                y = s.run(r[0], x, k)
                if s.bi:
                    y = torch.cat([y, s.run(r[1], x.flip(1), k).flip(1)], -1)
            x = y + x if s.res and y.shape == x.shape else y
            if i < s.n - 1:
                x = s.p(x)
        return x


class Quasi(nn.Module):
    """Simple recurrent unit and quasi-recurrent network: the only recursion is a moving average of the memory."""

    def __init__(s, a, d, kind):
        super().__init__()
        s.kind, s.d = kind, d
        s.l = nn.Conv1d(a, 3 * d, 2 if kind == "qrnn" else 1)
        s.s = nn.Linear(a, d)

    def forward(s, x):
        u = x.transpose(1, 2)
        z, f, o = s.l(Fn.pad(u, (1, 0)) if s.kind == "qrnn" else u).transpose(1, 2).chunk(3, -1)
        f, o = torch.sigmoid(f), torch.sigmoid(o)
        c, C = torch.zeros_like(z[:, 0]), []
        for t in range(x.shape[1]):
            c = f[:, t] * c + (1 - f[:, t]) * z[:, t]
            C.append(c)
        c = torch.stack(C, 1)
        return o * torch.tanh(c) + ((1 - o) * s.s(x) if s.kind == "sru" else 0)


class AddAtt(nn.Module):
    """Additive attention over the hidden states."""

    def __init__(s, d):
        super().__init__()
        s.a, s.v = nn.Linear(d, d), nn.Linear(d, 1, bias=False)

    def forward(s, h):
        w = torch.softmax(s.v(torch.tanh(s.a(h)))[..., 0], -1)
        return (w[..., None] * h).sum(1), w


class RecNet(nn.Module):
    """Recurrent networks and their relatives. c.cell: cell; c.v: architecture."""

    def __init__(s, c):
        super().__init__()
        s.c, s.v = c, c.v
        d, a, n = c.d, c.C, c.n
        v = c.v
        s.pre = None
        if v in ("cnn", "cnnbi"):
            s.pre = nn.Sequential(nn.Conv1d(a, d, 3, padding=1), nn.ReLU(), nn.Conv1d(d, d, 3, padding=1), nn.ReLU(), nn.Dropout(c.p))
            a = d
        elif v == "tcn":
            s.pre = nn.Sequential(*[TcnB(a if i == 0 else d, d, 3, 2 ** i, c.p) for i in range(2)])
            a = d
        elif v == "ae":
            s.en, s.de, s.back = Rec(c.cell, a, d, 1), Rec(c.cell, d, d, 1), nn.Linear(d, c.C)
            a = d
        elif v == "wav":                                                       # smooth part and details, one branch each
            s.w = [q for q in (2, 4, 8) if q < c.L] or [2]
            s.R = nn.ModuleList([Rec(c.cell, c.C, max(8, d // 2), n, p=c.p) for _ in range(len(s.w) + 1)])
            s.h = Head(c, max(8, d // 2) * (len(s.w) + 1))
            return
        elif v == "conv":
            s.k = c.s if c.s > 1 and c.L >= 2 * c.s else max(3, c.L // 4)
            s.q = c.L // s.k
            s.g, s.d1 = nn.Conv1d(c.C + d, 4 * d, 3, padding=1), d
            s.h = Head(c, d * s.k)
            return
        s.R = Rec(c.cell, a, d, n, v in ("bi", "cnnbi", "biatt"), c.p, v == "res", v == "dil")
        o = s.R.out
        if v in ("att", "cnnbi", "biatt"):
            s.at = AddAtt(o)
        elif v == "tpa":
            s.cv, s.wm, s.k = nn.Conv1d(1, 8, c.L), nn.Linear(o, 8, bias=False), nn.Linear(8 + o, o)
        elif v == "trf":
            s.E = nn.ModuleList([EncL(o, c.heads if o % c.heads == 0 else 1, c.p) for _ in range(1)])
        elif v == "lstnet":
            s.sk = c.s if c.s > 1 and c.L >= 2 * c.s else max(2, c.L // 4)
            s.S = Rec("gru" if c.cell == "gru" else "lstm", a, 8, 1)
            s.ar = nn.Linear(min(c.L, 8), c.H * c.O)
            o = o + 8 * s.sk
        s.dr, s.h = nn.Dropout(c.p), Head(c, o)

    def forward(s, x, f):
        v = s.v
        if v == "wav":
            r, P = x, []
            for q in s.w:
                a = movavg(r, q + 1)
                P.append(r - a)
                r = a
            P.append(r)
            return s.h(torch.cat([R(p)[:, -1] for R, p in zip(s.R, P)], -1))
        if v == "conv":
            z = x[:, -s.q * s.k:].reshape(len(x), s.q, s.k, -1).permute(1, 0, 3, 2)
            h = c = torch.zeros(len(x), s.d1, s.k, device=x.device)
            for t in range(s.q):
                i, g, o, u = s.g(torch.cat([z[t], h], 1)).chunk(4, 1)
                c = torch.sigmoid(g + 1) * c + torch.sigmoid(i) * torch.tanh(u)
                h = torch.sigmoid(o) * torch.tanh(c)
            return s.h(h.flatten(1))
        z = x
        if v in ("cnn", "cnnbi", "tcn"):
            z = s.pre(x.transpose(1, 2)).transpose(1, 2)
        if v == "ae":
            z = s.en(x)
            s.aux = .3 * Fn.mse_loss(s.back(s.de(z[:, -1:].expand(-1, x.shape[1], -1))), x)
        H = s.R(z)
        s.hid = H
        if v in ("att", "cnnbi", "biatt"):
            h, s.att = s.at(H)
        elif v == "tpa":
            q = s.cv(H.transpose(1, 2).reshape(-1, 1, H.shape[1])).view(len(x), H.shape[2], 8)
            w = torch.sigmoid((q * s.wm(H[:, -1])[:, None]).sum(-1))
            h = s.k(torch.cat([(w[..., None] * q).sum(1), H[:, -1]], -1))
        elif v == "trf":
            for e in s.E:
                H, s.att2 = e(H)
            h = H[:, -1]
        elif v == "lstnet":
            q = x.shape[1] // s.sk
            u = z[:, -q * s.sk:].reshape(len(x), q, s.sk, -1).transpose(1, 2).reshape(len(x) * s.sk, q, -1)
            h = torch.cat([H[:, -1], s.S(u)[:, -1].reshape(len(x), -1)], -1)
            return s.h(s.dr(h)) + s.ar(x[:, -s.ar.in_features:, 0]).view(-1, s.c.H, s.c.O)
        else:
            h = torch.cat([H[:, -1, :s.R.d], H[:, 0, s.R.d:]], -1) if v == "bi" else H[:, -1]
        return s.h(s.dr(h))


class XLstm(nn.Module):
    """Blocks of sLSTM and mLSTM; xLSTMTime splits trend and season first."""

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        s.i = nn.Linear(c.C * (2 if c.v == "time" else 1), d)
        K = {"s": "s", "m": "m", "sm": "sm", "time": "s"}[c.v]
        s.B, s.N, s.F, s.M = nn.ModuleList(), nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        for i in range(max(c.n, len(K))):
            s.B.append(Rec("slstm" if K[i % len(K)] == "s" else "mlstm", d, d, 1))
            s.N.append(nn.LayerNorm(d))
            s.M.append(nn.LayerNorm(d))
            s.F.append(mlp(d, 2 * d, d, "gelu", c.p))
        s.h = Head(c, d)

    def forward(s, x, f):
        if s.c.v == "time":
            t = movavg(x, max(5, s.c.s))
            x = torch.cat([t, x - t], -1)
        h = s.i(x)
        for b, n, m, q in zip(s.B, s.N, s.M, s.F):
            h = h + b(n(h))
            h = h + q(m(h))
        s.hid = h
        return s.h(h[:, -1])


class Seq2(nn.Module):
    """Encoder and decoder: plain, with attention (Bahdanau, Luong), dual-stage, multi-horizon."""

    def __init__(s, c):
        super().__init__()
        s.c, s.v, d = c, c.v, c.d
        s.E = Rec(c.cell, c.C if c.v != "da" else c.C, d, c.n, p=c.p)
        if c.v == "mq":
            s.g, s.l = nn.Linear(d + c.H * c.K, d * (c.H + 1)), mlp(2 * d + c.K, d, c.O, "relu", c.p)
            return
        s.D = Cell(c.cell if c.cell in ("lstm", "gru") else "gru", 1 + c.K + (d if c.v in ("bah", "da") else 0), d)
        s.i = nn.Linear(d, d)
        s.o = nn.Linear(2 * d if c.v != "ed" else d, c.O)
        if c.v in ("bah", "da"):
            s.a1, s.a2, s.va = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 1)
        if c.v == "luong":
            s.w = nn.Linear(d, d, bias=False)
            s.o = nn.Sequential(nn.Linear(2 * d, d), nn.Tanh(), nn.Linear(d, c.O))
        if c.v == "da":
            s.ia = nn.Sequential(nn.Linear(c.L, d), nn.Tanh(), nn.Linear(d, 1))

    def forward(s, x, f):
        c = s.c
        if s.v == "mq":
            h = s.E(x)[:, -1]
            q = Fn.relu(s.g(torch.cat([h, f.flatten(1)], -1) if c.K else h)).view(len(x), c.H + 1, -1)
            z = torch.cat([q[:, 1:], q[:, :1].expand(-1, c.H, -1)], -1)
            return s.l(torch.cat([z, f], -1) if c.K else z)
        if s.v == "da":
            w = torch.softmax(s.ia(x.transpose(1, 2))[..., 0], -1)
            s.chan = w
            x = x * w[:, None] * x.shape[-1]
        E = s.E(x)
        S = s.D.init(len(x), x.device)
        S = (torch.tanh(s.i(E[:, -1])),) + S[1:]
        y, o, A = x[:, -1, :1], [], []
        for t in range(c.H):
            u = [y] + ([f[:, t]] if c.K else [])
            if s.v in ("bah", "da"):
                w = torch.softmax(s.va(torch.tanh(s.a1(E) + s.a2(S[0])[:, None]))[..., 0], -1)
                k = (w[..., None] * E).sum(1)
                u.append(k)
                A.append(w)
            S = s.D(torch.cat(u, -1), S)
            if s.v == "luong":
                w = torch.softmax((s.w(E) * S[0][:, None]).sum(-1), -1)
                k = (w[..., None] * E).sum(1)
                A.append(w)
            v = s.o(S[0] if s.v == "ed" else torch.cat([S[0], k], -1))
            o.append(v)
            y = v[:, c.mid:c.mid + 1]
        if A:
            s.att2 = torch.stack(A, 1)
        return torch.stack(o, 1)


# ==================================================================== convolutions
class TcnB(nn.Module):
    def __init__(s, a, b, k, dil, p, gate=False, causal=True):
        super().__init__()
        W = nn.utils.parametrizations.weight_norm
        s.pad, s.gate = ((k - 1) * dil, 0) if causal else (((k - 1) * dil) // 2, (k - 1) * dil - ((k - 1) * dil) // 2), gate
        s.c1, s.c2 = W(nn.Conv1d(a, 2 * b if gate else b, k, dilation=dil)), W(nn.Conv1d(b, b, k, dilation=dil))
        s.r, s.p = nn.Conv1d(a, b, 1) if a != b else nn.Identity(), nn.Dropout(p)

    def forward(s, x):
        u = s.c1(Fn.pad(x, s.pad))
        u = s.p(Fn.glu(u, 1) if s.gate else Fn.relu(u))
        return Fn.relu(s.r(x) + s.p(Fn.relu(s.c2(Fn.pad(u, s.pad)))))


class Tcn(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        s.B = nn.Sequential(*[TcnB(c.C if i == 0 else d, d, c.ker, 2 ** i, c.p, c.v == "gate", c.v != "bi") for i in range(max(c.n, 1))])
        s.at = AddAtt(d) if c.v == "att" else None
        s.R = Rec("gru", d, d, 1) if c.v == "gru" else None
        s.h = Head(c, d)

    def forward(s, x, f):
        z = s.B(x.transpose(1, 2)).transpose(1, 2)
        if s.R is not None:
            z = s.R(z)
        if s.at is not None:
            h, s.att = s.at(z)
            return s.h(h + z[:, -1])
        return s.h(z[:, -1])


class Cnn(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c, s.v, d = c, c.v, c.d
        k = c.ker
        if c.v == "cnn":
            L = []
            for i in range(c.n):
                L += [nn.Conv1d(c.C if i == 0 else d, d, k, padding=k // 2), nn.ReLU()] + ([nn.MaxPool1d(2, ceil_mode=True)] if c.L // 2 ** (i + 1) >= 3 else []) + [nn.Dropout(c.p)]
            s.B = nn.Sequential(*L)
            with torch.no_grad():
                q = s.B(torch.zeros(1, c.C, c.L)).numel()
            s.h = Head(c, q)
        elif c.v in ("inc", "res"):
            q = max(4, d // 4)
            s.B, s.S = nn.ModuleList(), nn.ModuleList()
            for i in range(c.n):
                a = c.C if i == 0 else 4 * q
                s.B.append(nn.ModuleList([nn.Conv1d(a, q, z, padding="same") for z in (1, 3, 5, 9)]) if c.v == "inc" else nn.ModuleList([nn.Conv1d(a, 4 * q, k, padding="same"), nn.Conv1d(4 * q, 4 * q, k, padding="same")]))
                s.S.append(nn.Conv1d(a, 4 * q, 1))
            s.p, s.h = nn.Dropout(c.p), Head(c, 8 * q)
        elif c.v == "mq":
            s.B = nn.Sequential(*[TcnB(c.C if i == 0 else d, d, 2, 2 ** i, c.p) for i in range(max(2, c.n))])
            s.g, s.l = nn.Linear(d + c.H * c.K, d * (c.H + 1)), mlp(2 * d + c.K, d, c.O, "relu", c.p)
        else:                                                                 # MICN: local and global convolutions at several scales, trend by regression
            s.i = nn.Linear(c.C, d)
            s.ks = [q for q in (3, 5, 9) if q < c.L] or [3]
            s.lo = nn.ModuleList([nn.Conv1d(d, d, q, stride=max(1, q // 2), padding=q // 2) for q in s.ks])
            s.gl = nn.ModuleList([nn.Conv1d(d, d, 1 + (c.L - 1 + 2 * (q // 2) - (q - 1)) // max(1, q // 2)) for q in s.ks])
            s.m, s.h, s.t = nn.Linear(len(s.ks) * d, d), Head(c, d), Head(c, c.L)

    def forward(s, x, f):
        c = s.c
        z = x.transpose(1, 2)
        if s.v == "cnn":
            return s.h(s.B(z).flatten(1))
        if s.v in ("inc", "res"):
            for b, k in zip(s.B, s.S):
                u = torch.cat([q(z) for q in b], 1) if s.v == "inc" else b[1](Fn.relu(b[0](z)))
                z = s.p(Fn.relu(u + k(z)))
            return s.h(torch.cat([z.mean(-1), z[..., -1]], -1))
        if s.v == "mq":
            h = s.B(z)[..., -1]
            q = Fn.relu(s.g(torch.cat([h, f.flatten(1)], -1) if c.K else h)).view(len(x), c.H + 1, -1)
            y = torch.cat([q[:, 1:], q[:, :1].expand(-1, c.H, -1)], -1)
            return s.l(torch.cat([y, f], -1) if c.K else y)
        t = sum(movavg(x, q + 2) for q in s.ks) / len(s.ks)
        u = s.i(x - t).transpose(1, 2)
        P = [torch.tanh(g(torch.tanh(l(u))))[..., 0] for l, g in zip(s.lo, s.gl)]
        a, b = s.h(s.m(torch.cat(P, -1))), s.t(t[..., 0])
        s.parts = {"Season and cycles": a[..., 0], "Trend": b[..., 0]}
        return a + b


class WaveNet(nn.Module):
    def __init__(s, c):
        super().__init__()
        d, s.c = c.d, c
        s.i = nn.Conv1d(c.C, d, 1)
        s.D = [2 ** (i % 6) for i in range(max(c.n, 1))]
        s.f = nn.ModuleList([nn.Conv1d(d, 2 * d, 2, dilation=q) for q in s.D])
        s.r, s.k = nn.ModuleList([nn.Conv1d(d, d, 1) for _ in s.D]), nn.ModuleList([nn.Conv1d(d, d, 1) for _ in s.D])
        s.p, s.o, s.h = nn.Dropout(c.p), nn.Linear(d, d), Head(c, d)

    def forward(s, x, f):
        z, S = s.i(x.transpose(1, 2)), 0.
        for q, a, r, k in zip(s.D, s.f, s.r, s.k):
            u, g = a(Fn.pad(z, (q, 0))).chunk(2, 1)
            u = s.p(torch.tanh(u) * torch.sigmoid(g))
            S, z = S + k(u)[..., -1], z + r(u)
        return s.h(Fn.relu(s.o(Fn.relu(S))))


class Sci(nn.Module):
    """SCINet: the window is split into even and odd periods again and again; the halves talk to each other."""

    def __init__(s, c):
        super().__init__()
        s.c = c
        s.lv = max(1, min(c.n, int(math.log2(max(2, c.L // 3)))))
        s.L = c.L // 2 ** s.lv * 2 ** s.lv
        q = lambda: nn.Sequential(nn.ReplicationPad1d(2), nn.Conv1d(c.C, c.d, 3), nn.LeakyReLU(.01), nn.Dropout(c.p), nn.Conv1d(c.d, c.C, 3), nn.Tanh())
        s.B = nn.ModuleList([nn.ModuleList([q() for _ in range(4)]) for _ in range(2 ** s.lv - 1)])
        s.h = Head(c, s.L * c.C)

    def go(s, x, i, l):
        if l == s.lv:
            return x
        e, o = x[..., ::2], x[..., 1::2]
        a, b, u, v = s.B[i]
        e1, o1 = e * torch.exp(a(o)), o * torch.exp(b(e))
        e2, o2 = e1 + u(o1), o1 - v(e1)
        return torch.stack([s.go(e2, 2 * i + 1, l + 1), s.go(o2, 2 * i + 2, l + 1)], -1).flatten(-2)

    def forward(s, x, f):
        z = x[:, -s.L:].transpose(1, 2)
        return s.h((z + s.go(z, 0, 0)).flatten(1))


class Times(nn.Module):
    """TimesNet (periods folded into two dimensions) and ModernTCN (large kernels on patches)."""

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        if c.v == "times":
            s.i, s.x = nn.Linear(c.C, d), nn.Linear(c.L, c.L + c.H)
            s.B = nn.ModuleList([nn.ModuleList([nn.Conv2d(d, d, q, padding=q // 2) for q in (1, 3, 5)]) for _ in range(c.n)])
            s.N, s.o, s.p = nn.ModuleList([nn.LayerNorm(d) for _ in range(c.n)]), nn.Linear(d, c.O), nn.Dropout(c.p)
            s.k = 3
        else:
            s.pl = min(max(2, c.L // 8), 8)
            s.st = max(1, s.pl // 2)
            s.i = nn.Conv1d(c.C, d, s.pl, stride=s.st)
            q = (c.L - s.pl) // s.st + 1
            k = min(2 * (q // 2) + 1, 15)
            s.dw = nn.ModuleList([nn.Conv1d(d, d, k, padding=k // 2, groups=d) for _ in range(c.n)])
            s.N, s.ff = nn.ModuleList([nn.BatchNorm1d(d) for _ in range(c.n)]), nn.ModuleList([nn.Sequential(nn.Conv1d(d, 2 * d, 1), nn.GELU(), nn.Dropout(c.p), nn.Conv1d(2 * d, d, 1)) for _ in range(c.n)])
            s.h = Head(c, d * q)

    def forward(s, x, f):
        if s.c.v != "times":
            z = s.i(x.transpose(1, 2))
            for w, n, q in zip(s.dw, s.N, s.ff):
                z = z + q(n(w(z)))
            return s.h(z.flatten(1))
        z = s.x(s.i(x).transpose(1, 2)).transpose(1, 2)
        T = z.shape[1]
        for B, N in zip(s.B, s.N):
            A = torch.fft.rfft(z, dim=1).abs()
            m = A.mean((0, 2)).detach().clone()
            m[0] = 0
            top = torch.topk(m, min(s.k, len(m) - 1)).indices
            w = torch.softmax(A[:, top].mean(-1), -1)
            U = []
            for q in top.tolist():
                P = max(1, T // max(q, 1))
                n = -(-T // P)
                u = Fn.pad(z.transpose(1, 2), (0, n * P - T)).reshape(len(z), -1, n, P)
                U.append(sum(b(Fn.gelu(u)) for b in B).flatten(2)[..., :T].transpose(1, 2) / len(B))
            s.periods = [T / max(q, 1) for q in top.tolist()]
            z = N(z + s.p((torch.stack(U, -1) * w[:, None, None]).sum(-1)))
        return s.o(z[:, -s.c.H:])


# ==================================================================== attention
def posenc(L, d):
    t, k = torch.arange(L)[:, None], torch.arange(0, d, 2)
    P = torch.zeros(L, d)
    w = torch.exp(-math.log(1e4) * k / d)
    P[:, 0::2], P[:, 1::2] = torch.sin(t * w), torch.cos(t * w)[:, :d // 2]
    return P


class Att(nn.Module):
    """Attention. kind: full, causal, log (log-sparse), local, prob (sparse queries), auto (by lags), four (in the frequency domain), ns (non-stationary)."""

    def __init__(s, d, h, p=0., kind="full", conv=False):
        super().__init__()
        s.d, s.h, s.kind, s.conv = d, h, kind, conv
        s.q, s.k, s.v, s.o, s.p = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, d), nn.Dropout(p)
        if conv:
            s.cq, s.ck = nn.Conv1d(d, d, 3), nn.Conv1d(d, d, 3)
        if kind == "four":
            s.wr = nn.Parameter(torch.randn(h, d // h, d // h, 16, 2) * .5 / d)

    def forward(s, x, y=None, tau=None, delta=None):
        y = x if y is None else y
        B, L, S, h = len(x), x.shape[1], y.shape[1], s.h
        if s.conv:
            q, k = s.cq(Fn.pad(x.transpose(1, 2), (2, 0))).transpose(1, 2), s.ck(Fn.pad(y.transpose(1, 2), (2, 0))).transpose(1, 2)
        else:
            q, k = s.q(x), s.k(y)
        sp = lambda u: u.view(B, u.shape[1], h, -1).transpose(1, 2)
        q, k, v = sp(q), sp(k), sp(s.v(y))
        if s.kind == "four":
            Q = torch.fft.rfft(q, dim=2)
            m = min(16, Q.shape[2])
            W = torch.view_as_complex(s.wr.contiguous())[..., :m]
            o = torch.zeros(B, h, L // 2 + 1, q.shape[-1], dtype=torch.cfloat, device=x.device)
            o[:, :, :m] = torch.einsum("bhme,heam->bhma", Q[:, :, :m], W)
            return s.o(torch.fft.irfft(o, n=L, dim=2).transpose(1, 2).reshape(B, L, -1)), None
        if s.kind == "auto":
            if S < L:
                k, v = (Fn.pad(u, (0, 0, 0, L - S)) for u in (k, v))
            else:
                k, v = k[:, :, :L], v[:, :, :L]
            R = torch.fft.irfft(torch.fft.rfft(q, dim=2) * torch.conj(torch.fft.rfft(k, dim=2)), n=L, dim=2).mean((1, 3))
            t = max(1, min(L - 1, int(2 * math.log(L) + 1)))
            w, i = torch.topk(R, t, -1)
            w = torch.softmax(w, -1)
            j = (torch.arange(L, device=x.device)[None, None] + i[..., None]) % L
            o = sum(w[:, a, None, None, None] * torch.gather(v, 2, j[:, a][:, None, :, None].expand(-1, h, -1, v.shape[-1])) for a in range(t))
            s.lagw = (i, w)
            return s.o(o.transpose(1, 2).reshape(B, L, -1)), None
        a = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        if tau is not None:
            a = a * tau[:, None, None, None] + delta[:, None, None]
        if s.kind == "prob" and L > 6:                                          # only the most informative queries attend
            u = min(L, max(3, int(3 * math.log(L))))
            M = a.max(-1).values - a.mean(-1)
            keep = torch.zeros_like(M, dtype=torch.bool).scatter_(-1, torch.topk(M, u, -1).indices, True)
            w = torch.softmax(a, -1)
            o = torch.where(keep[..., None], w @ v, v.mean(2, keepdim=True).expand(-1, -1, L, -1))
        else:
            if s.kind in ("causal", "log", "local"):
                t = torch.arange(L, device=x.device)
                g = t[:, None] - t[None]
                m = g >= 0
                if s.kind == "log":
                    m = m & ((g == 0) | ((g & (g - 1)) == 0) | (g < 3))
                if s.kind == "local":
                    m = m & (g < max(3, L // 4))
                a = a.masked_fill(~m, -1e9)
            w = s.p(torch.softmax(a, -1))
            o = w @ v
        return s.o(o.transpose(1, 2).reshape(B, L, -1)), w.mean(1)


class EncL(nn.Module):
    def __init__(s, d, h, p, kind="full", conv=False, ff=2):
        super().__init__()
        s.a, s.n1, s.n2, s.f, s.p = Att(d, h, p, kind, conv), nn.LayerNorm(d), nn.LayerNorm(d), mlp(d, ff * d, d, "gelu", p), nn.Dropout(p)

    def forward(s, x, tau=None, delta=None):
        z, w = s.a(s.n1(x), None, tau, delta)
        x = x + s.p(z)
        return x + s.p(s.f(s.n2(x))), w


class DecL(nn.Module):
    def __init__(s, d, h, p, kind="full"):
        super().__init__()
        s.a, s.b, s.f = Att(d, h, p, "full"), Att(d, h, p, "full"), mlp(d, 2 * d, d, "gelu", p)
        s.n = nn.ModuleList([nn.LayerNorm(d) for _ in range(3)])

    def forward(s, x, m):
        x = x + s.a(s.n[0](x))[0]
        z, w = s.b(s.n[1](x), m)
        x = x + z
        return x + s.f(s.n[2](x)), w


class Trans(nn.Module):
    """Encoder and decoder. c.v: van, enc, dec, log, local, ns, inf, ets, pyr."""

    def __init__(s, c):
        super().__init__()
        s.c, s.v, d = c, c.v, c.d
        kind = {"dec": "causal", "log": "log", "local": "local", "inf": "prob"}.get(c.v, "full")
        s.i = nn.Linear(c.C, d)
        s.register_buffer("P", posenc(c.L + c.H, d))
        s.E = nn.ModuleList([EncL(d, c.heads, c.p, kind, c.v == "log") for _ in range(c.n)])
        s.dist = nn.ModuleList([nn.Conv1d(d, d, 3, padding=1) for _ in range(c.n - 1)]) if c.v == "inf" and c.L >= 12 else None
        s.N = nn.LayerNorm(d)
        if c.v in ("van", "ns", "inf"):
            s.di, s.D, s.o = nn.Linear(c.C + c.K, d), nn.ModuleList([DecL(d, c.heads, c.p) for _ in range(1)]), nn.Linear(d, c.O)
        elif c.v == "pyr":
            s.co = nn.ModuleList([nn.Conv1d(d, d, 2, stride=2), nn.Conv1d(d, d, 2, stride=2)]) if c.L >= 8 else nn.ModuleList()
            s.h = Head(c, d * (1 + len(s.co)))
        else:
            s.h = Head(c, d)
        if c.v == "ns":
            s.ta, s.de = mlp(2 * c.C, d, 1), mlp(2 * c.C, d, c.L)

    def forward(s, x, f):
        c, tau, de = s.c, None, None
        if s.v == "ns":
            m, sd = x.mean(1, keepdim=True), x.std(1, keepdim=True) + 1e-3
            st = torch.cat([m, sd], -1).flatten(1)
            tau, de = torch.exp(s.ta(st)[:, 0].clamp(-3, 3)), s.de(st)
            x = (x - m) / sd
        h = s.i(x) + s.P[:c.L]
        A = []
        if s.v == "pyr":
            Z = [h]
            for q in s.co:
                Z.append(q(Z[-1].transpose(1, 2)).transpose(1, 2))
            k = [z.shape[1] for z in Z]
            h = torch.cat(Z, 1)
        for i, e in enumerate(s.E):
            h, w = e(h, tau, de)
            if w is not None and not A:
                A.append(w)
            if s.dist is not None and i < len(s.dist):
                h = Fn.max_pool1d(Fn.elu(s.dist[i](h.transpose(1, 2))), 3, 2, 1).transpose(1, 2)
        h = s.N(h)
        s.att2 = A[0] if A else None
        if s.v == "pyr":
            e = np.cumsum(k) - 1
            return s.h(torch.cat([h[:, j] for j in e], -1))
        if s.v in ("van", "ns", "inf"):
            u = x.new_zeros(len(x), c.H, c.C + c.K)
            u[..., :c.C] = x[:, -1:]
            if c.K:
                u[..., c.C:] = f
            y = s.di(u) + s.P[c.L:c.L + c.H]
            for q in s.D:
                y, s.att2 = q(y, h)
            o = s.o(y)
            return o * sd[..., :1] + (m[..., :1] if c.O == 1 or c.loc else 0) if s.v == "ns" and (c.O == 1 or c.loc) else o
        return s.h(h[:, -1])


class EtsF(nn.Module):
    """ETSformer: level, damped growth and seasonal layers."""

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        s.i, s.al = nn.Linear(c.C, d), nn.Parameter(torch.zeros(c.n))
        s.al0, s.be, s.ph = nn.Parameter(torch.zeros(1)), nn.Parameter(torch.ones(1)), nn.Parameter(torch.ones(1))
        s.F, s.N = nn.ModuleList([mlp(d, 2 * d, d, "gelu", c.p) for _ in range(c.n)]), nn.ModuleList([nn.LayerNorm(d) for _ in range(c.n)])
        s.g, s.se, s.lo = nn.Linear(d, c.O), nn.Linear(d, c.O), Head(c, 1)
        s.k = max(1, min(4, c.L // 4))

    def forward(s, x, f):
        c = s.c
        L, H = c.L, c.H
        t = torch.arange(L - 1, -1, -1, device=x.device).float()
        w = torch.softmax(t * torch.log(1 - torch.sigmoid(s.al0) * .98), 0)
        lev = (w[:, None] * x[..., :1]).sum(1)
        r, G, Sx = s.i(x), 0., 0.
        for i in range(c.n):
            F = torch.fft.rfft(r, dim=1)                                        # season: the strongest frequencies go on
            A = F.abs().mean(-1)
            A[:, 0] = 0
            j = torch.topk(A, min(s.k, A.shape[1] - 1), -1).indices
            u = torch.arange(L + H, device=x.device).float()
            co = torch.gather(F, 1, j[..., None].expand(-1, -1, F.shape[-1]))
            an = 2 * math.pi * j[..., None].float() * u / L
            S = 2 / L * (co.real.transpose(1, 2) @ torch.cos(an) - co.imag.transpose(1, 2) @ torch.sin(an)).transpose(1, 2)
            Sx = Sx + S[:, L:]
            r = r - S[:, :L]
            dr = r - torch.cat([r[:, :1], r[:, :-1]], 1)
            wg = torch.softmax(t * torch.log(1 - torch.sigmoid(s.al[i]) * .98), 0)
            g = (wg[:, None] * dr).sum(1)
            G = G + g
            r = r - wg[None, :, None] * g[:, None] * L
            r = s.N[i](r + s.F[i](r))
        ph = torch.sigmoid(s.ph)
        q = torch.cumsum(ph ** torch.arange(1, H + 1, device=x.device), 0)
        a, b = s.g(G)[:, None] * q[None, :, None], s.se(Sx)
        l0 = lev[:, None].expand(-1, H, -1) * (torch.tensor([1.] + [0.] * (c.O - 1), device=x.device) if not c.loc else torch.ones(c.O, device=x.device))
        s.parts = {"Level": l0[..., 0], "Growth": a[..., 0], "Season": b[..., 0]}
        return l0 + a + b


class AutoF(nn.Module):
    """Autoformer and FEDformer: decomposition inside the network, attention by lags or by frequencies."""

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        k = "auto" if c.v == "auto" else "four"
        s.i, s.j = nn.Linear(c.C, d), nn.Linear(c.C + c.K, d)
        s.E, s.Fe = nn.ModuleList([Att(d, c.heads, c.p, k) for _ in range(c.n)]), nn.ModuleList([mlp(d, 2 * d, d, "gelu", c.p) for _ in range(c.n)])
        s.a, s.b, s.f = Att(d, c.heads, c.p, k), Att(d, c.heads, c.p, "auto"), mlp(d, 2 * d, d, "gelu", c.p)
        s.o, s.t = nn.Linear(d, c.O), nn.ModuleList([nn.Linear(d, c.O) for _ in range(3)])
        s.k = max(5, min(25, c.s + 1 if c.s > 1 else 7))
        s.lin = Head(c, c.L)

    def forward(s, x, f):
        c = s.c
        h = s.i(x)
        for a, q in zip(s.E, s.Fe):
            h = h + a(h)[0]
            h = h - movavg(h, s.k)
            h = h + q(h)
            h = h - movavg(h, s.k)
        lab = c.L // 2
        t0 = movavg(x, s.k)
        se = torch.cat([(x - t0)[:, -lab:], x.new_zeros(len(x), c.H, c.C)], 1)
        if c.K:
            se = torch.cat([se, torch.cat([x.new_zeros(len(x), lab, c.K), f], 1)], -1)
        y = s.j(se)
        T = 0.
        for m, p in zip((lambda u: s.a(u)[0], lambda u: s.b(u, h)[0], s.f), s.t):
            y = y + m(y)
            q = movavg(y, s.k)
            y, T = y - q, T + p(q)
        s.lagw = getattr(s.b, "lagw", None)
        u, v = s.o(y)[:, -c.H:], T[:, -c.H:] + s.lin(t0[..., 0])
        s.parts = {"Season": u[..., 0], "Trend": v[..., 0]}
        return u + v


class Patch(nn.Module):
    """PatchTST: pieces of the window are the words. Channels apart or mixed; the season as patch length."""

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        s.pl = min(c.s, c.L // 2) if c.v == "sea" and c.s > 1 else min(c.pl or max(2, min(16, c.L // 4)), c.L)
        s.st = max(1, s.pl // 2) if c.v != "sea" else s.pl
        s.q = (c.L - s.pl) // s.st + 2
        s.i = nn.Linear(s.pl * (c.C if c.v == "mix" else 1), d)
        s.P = nn.Parameter(torch.randn(s.q, d) * .02)
        s.E, s.N = nn.ModuleList([EncL(d, c.heads, c.p) for _ in range(c.n)]), nn.LayerNorm(d)
        s.h = Head(c, d * s.q * (1 if c.v == "mix" or c.C == 1 else 2))

    def cut(s, x):
        z = torch.cat([x, x[:, -1:].expand(-1, s.st, -1)], 1)
        return z.unfold(1, s.pl, s.st)[:, :s.q]                                  # B, patches, C, length

    def forward(s, x, f):
        p = s.cut(x)
        B, q, C, l = p.shape
        z = p.flatten(2) if s.c.v == "mix" else p.transpose(1, 2).reshape(B * C, q, l)
        h = s.i(z) + s.P[:q]
        for e in s.E:
            h, s.att2 = e(h)
        h = s.N(h).flatten(1)
        if s.c.v != "mix" and C > 1:
            h = h.view(B, C, -1)
            s.att2 = s.att2.view(B, C, q, q)[:, 0]
            h = torch.cat([h[:, 0], h[:, 1:].mean(1)], -1)
        return s.h(h)


class ITr(nn.Module):
    """iTransformer (series are the words), Crossformer (time, then series), TimeXer (patches of the target meet the predictors)."""

    def __init__(s, c):
        super().__init__()
        s.c, s.v, d = c, c.v, c.d
        if c.v == "itr":
            s.i, s.E, s.h = nn.Linear(c.L, d), nn.ModuleList([EncL(d, c.heads, c.p) for _ in range(c.n)]), Head(c, d)
        else:
            s.pl = max(2, c.L // 6)
            s.q = c.L // s.pl
            s.i, s.P = nn.Linear(s.pl, d), nn.Parameter(torch.randn(1, 1, s.q, d) * .02)
            s.E = nn.ModuleList([EncL(d, c.heads, c.p) for _ in range(c.n)])
            if c.v == "cross":
                s.R = nn.Parameter(torch.randn(c.n, 1, 3, d) * .02)
                s.a, s.b, s.nn = nn.ModuleList([Att(d, c.heads, c.p) for _ in range(c.n)]), nn.ModuleList([Att(d, c.heads, c.p) for _ in range(c.n)]), nn.ModuleList([nn.LayerNorm(d) for _ in range(c.n)])
            else:
                s.g, s.x, s.a = nn.Parameter(torch.randn(1, 1, d) * .02), nn.Linear(c.L, d), nn.ModuleList([Att(d, c.heads, c.p) for _ in range(c.n)])
            s.h = Head(c, d * (s.q + (c.v == "exo")))
        s.N = nn.LayerNorm(d)

    def forward(s, x, f):
        c = s.c
        if s.v == "itr":
            h = s.i(x.transpose(1, 2))
            for e in s.E:
                h, s.chan2 = e(h)
            return s.h(s.N(h[:, 0]))
        z = s.i(x[:, -s.q * s.pl:].reshape(len(x), s.q, s.pl, c.C).permute(0, 3, 1, 2)) + s.P
        B, C, q, d = z.shape
        if s.v == "cross":
            for i, e in enumerate(s.E):
                u, w = e(z.reshape(B * C, q, d))
                s.att2 = w.view(B, C, q, q)[:, 0]
                u = u.view(B, C, q, d).transpose(1, 2).reshape(B * q, C, d)
                r, _ = s.a[i](s.R[i].expand(B * q, -1, -1), u)                   # a few routers collect and give back
                u = s.nn[i](u + s.b[i](u, r)[0])
                z = u.view(B, q, C, d).transpose(1, 2)
            return s.h(s.N(z[:, 0]).flatten(1))
        h, X = torch.cat([z[:, 0], s.g.expand(B, -1, -1)], 1), s.x(x.transpose(1, 2))
        for e, a in zip(s.E, s.a):
            h, w = e(h)
            g, s.chan2 = a(h[:, -1:], X)
            h = torch.cat([h[:, :-1], h[:, -1:] + g], 1)
            s.att2 = w
        return s.h(s.N(h).flatten(1))


class Grn(nn.Module):
    """Gated residual network."""

    def __init__(s, a, d, b=None, p=0., k=0):
        super().__init__()
        b = b or a
        s.a, s.c, s.b, s.g, s.s, s.n, s.p = nn.Linear(a, d), nn.Linear(k, d, bias=False) if k else None, nn.Linear(d, d), nn.Linear(d, 2 * b), nn.Linear(a, b) if a != b else nn.Identity(), nn.LayerNorm(b), nn.Dropout(p)

    def forward(s, x, c=None):
        h = s.a(x) + (s.c(c) if c is not None and s.c is not None else 0)
        return s.n(s.s(x) + Fn.glu(s.g(s.p(s.b(Fn.elu(h)))), -1))


class Tft(nn.Module):
    """Temporal fusion transformer: choice of variables, recurrent layer, gates, attention that can be read."""

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        s.ex = nn.ModuleList([nn.Linear(1, d) for _ in range(c.C)])
        s.vx, s.gx = Grn(d * c.C, d, c.C, c.p), nn.ModuleList([Grn(d, d, d, c.p) for _ in range(c.C)])
        k = max(c.K, 1)
        s.ef = nn.ModuleList([nn.Linear(1, d) for _ in range(k)])
        s.vf, s.gf = Grn(d * k, d, k, c.p), nn.ModuleList([Grn(d, d, d, c.p) for _ in range(k)])
        s.E, s.D = nn.LSTM(d, d, batch_first=True), nn.LSTM(d, d, batch_first=True)
        s.g1, s.n1 = nn.Linear(d, 2 * d), nn.LayerNorm(d)
        s.st, s.a = Grn(d, d, d, c.p), Att(d, c.heads, c.p, "causal")
        s.g2, s.n2, s.po, s.g3, s.n3 = nn.Linear(d, 2 * d), nn.LayerNorm(d), Grn(d, d, d, c.p), nn.Linear(d, 2 * d), nn.LayerNorm(d)
        s.o = nn.Linear(d, c.O)

    def sel(s, x, E, V, G):
        e = torch.stack([l(x[..., i:i + 1]) for i, l in enumerate(E)], -2)
        w = torch.softmax(V(e.flatten(-2)), -1)
        return (w[..., None] * torch.stack([g(e[..., i, :]) for i, g in enumerate(G)], -2)).sum(-2), w

    def forward(s, x, f):
        c = s.c
        if not c.K:
            f = (torch.arange(c.H, device=x.device).float() / c.H)[None, :, None].expand(len(x), -1, 1)
        u, s.chan = s.sel(x, s.ex, s.vx, s.gx)
        v, s.chanf = s.sel(f, s.ef, s.vf, s.gf)
        a, S = s.E(u)
        b, _ = s.D(v, S)
        z = s.n1(torch.cat([u, v], 1) + Fn.glu(s.g1(torch.cat([a, b], 1)), -1))
        q = s.st(z)
        h, w = s.a(q)
        s.att2 = w[:, -c.H:, :c.L]
        h = s.n2(q + Fn.glu(s.g2(h), -1))
        h = s.n3(z + Fn.glu(s.g3(s.po(h)), -1))
        return s.o(h[:, -c.H:])


# ==================================================================== linear and frequency
class Lin(nn.Module):
    """Linear maps from the window to the horizon."""

    def __init__(s, c):
        super().__init__()
        s.c, s.v = c, c.v
        i = c.L * c.C
        if c.v == "dlin":
            s.a, s.b = Head(c, i), Head(c, i)
        elif c.v == "sparse":                                                   # one small map for all phases of the season
            s.w = c.s if 1 < c.s <= c.L // 2 else 2
            s.q, s.m = c.L // s.w, -(-c.H // s.w)
            s.cv, s.a, s.sh = nn.Conv1d(1, 1, 2 * (s.w // 2) + 1, padding=s.w // 2, bias=False), nn.Linear(s.q, s.m, bias=False), nn.Parameter(torch.zeros(c.H, c.O))
        elif c.v == "cycle":
            s.w = c.s if c.s > 1 else 4
            s.Q, s.a = nn.Parameter(torch.zeros(s.w)), Head(c, i)
        else:
            s.a = Head(c, i)

    def forward(s, x, f, ph=None):
        c = s.c
        if s.v == "dlin":
            t = movavg(x, max(5, min(25, c.s + 1)))
            a, b = s.a((x - t).flatten(1)), s.b(t.flatten(1))
            s.parts = {"Season and rest": a[..., 0], "Trend": b[..., 0]}
            return a + b
        if s.v in ("nlin", "rlin"):
            m = x[:, -1:] if s.v == "nlin" else x.mean(1, keepdim=True)
            sd = 1. if s.v == "nlin" else x.std(1, keepdim=True)[..., :1] + 1e-3
            z = (x - m) / (sd if s.v == "rlin" else 1.)
            o = s.a(z.flatten(1))
            k = torch.ones(c.O, device=x.device) if c.loc else torch.tensor([1.] + [0.] * (c.O - 1), device=x.device)
            return (o * sd if c.O == 1 or c.loc else o) + m[..., :1] * k
        if s.v == "sparse":
            m = x[..., 0].mean(1, keepdim=True)
            z = x[..., 0] - m
            z = (s.cv(z[:, None])[:, 0, :c.L] + z)[:, -s.q * s.w:].view(len(x), s.q, s.w).transpose(1, 2)
            o = s.a(z).transpose(1, 2).flatten(1)[:, :c.H] + m
            return o[..., None] + s.sh if c.O == 1 or c.loc else torch.cat([o[..., None], s.sh[None, :, 1:].expand(len(x), -1, -1)], -1)
        if s.v == "cycle":
            j = (ph[:, None] + torch.arange(-c.L, c.H, device=x.device)) % s.w
            q = s.Q[j]
            z = torch.cat([x[..., :1] - q[:, :c.L, None], x[..., 1:]], -1)
            o = s.a(z.flatten(1))
            k = torch.ones(c.O, device=x.device) if c.loc else torch.tensor([1.] + [0.] * (c.O - 1), device=x.device)
            s.parts = {"Learned cycle": q[:, c.L:], "Rest": o[..., 0]}
            return o + q[:, c.L:, None] * k
        return s.a(x.flatten(1))


class Freq(nn.Module):
    """FITS, FreTS, FiLM and learned filters: the work is done on frequencies."""

    def __init__(s, c):
        super().__init__()
        s.c, s.v = c, c.v
        L, H, d = c.L, c.H, c.d
        s.nf = L // 2 + 1
        if c.v == "fits":
            s.cut = max(2, int(s.nf * .75))
            s.m = max(s.cut, int(s.cut * (L + H) / L))
            s.w = nn.Parameter(torch.randn(s.cut, s.m, 2) * .02)
            s.b, s.h = nn.Linear(c.C, 1), nn.Linear(1, c.O)
            nn.init.zeros_(s.b.weight)
            s.b.weight.data[0, 0] = 1
        elif c.v == "frets":
            s.e = nn.Parameter(torch.randn(1, 1, 16) * .1)
            s.r1, s.i1, s.b1 = nn.Parameter(torch.randn(16, 16) * .02), nn.Parameter(torch.randn(16, 16) * .02), nn.Parameter(torch.zeros(2, 16))
            s.r2, s.i2, s.b2 = nn.Parameter(torch.randn(16, 16) * .02), nn.Parameter(torch.randn(16, 16) * .02), nn.Parameter(torch.zeros(2, 16))
            s.o = nn.Sequential(nn.Linear(L * 16 * c.C, d), nn.LeakyReLU(), nn.Dropout(c.p))
            s.h = Head(c, d)
        elif c.v == "film":                                                     # Legendre memory with a frequency layer
            s.k = min(16, L)
            t = np.linspace(-1, 1, L)
            P = np.polynomial.legendre.legvander(t, s.k - 1) * np.sqrt((2 * np.arange(s.k) + 1) / L)
            s.register_buffer("P", torch.tensor(P, dtype=torch.float32))
            s.w, s.o, s.h = nn.Parameter(torch.randn(c.C, s.k, s.k) * .1 + torch.eye(s.k)), mlp(s.k * c.C, d, d, "gelu", c.p), Head(c, d)
        else:
            s.g = nn.Parameter(torch.randn(1, s.nf, c.C, 2) * .02 + torch.tensor([1., 0.]))
            s.o, s.h = nn.Sequential(nn.Linear(L * c.C, d), nn.GELU(), nn.Dropout(c.p)), Head(c, d)

    @staticmethod
    def cm(z, r, i, b):
        a = Fn.relu(z.real @ r - z.imag @ i + b[0])
        q = Fn.relu(z.imag @ r + z.real @ i + b[1])
        sh = lambda u: Fn.softshrink(u, .01)
        return torch.complex(sh(a), sh(q))

    def forward(s, x, f):
        c = s.c
        if s.v == "fits":
            z = s.b(x)[..., 0]
            m, sd = z.mean(1, keepdim=True), z.std(1, keepdim=True) + 1e-3
            F = torch.fft.rfft((z - m) / sd)[:, :s.cut]
            G = F @ torch.view_as_complex(s.w)
            o = torch.zeros(len(x), (c.L + c.H) // 2 + 1, dtype=torch.cfloat, device=x.device)
            k = min(s.m, o.shape[1])
            o[:, :k] = G[:, :k]
            y = torch.fft.irfft(o, n=c.L + c.H) * (c.L + c.H) / c.L * sd + m
            s.spec = F.abs()
            s.aux = .1 * Fn.mse_loss(y[:, :c.L], z)
            return y[:, c.L:, None] + (s.h.bias if c.O > 1 else 0) if c.O == 1 or c.loc else s.h(y[:, c.L:, None])
        if s.v == "frets":
            e = x[..., None] * s.e
            z = s.cm(torch.fft.rfft(e, dim=2, norm="ortho"), s.r1, s.i1, s.b1)
            e = e + torch.fft.irfft(z, n=x.shape[2], dim=2, norm="ortho") if x.shape[2] > 1 else e
            z = s.cm(torch.fft.rfft(e, dim=1, norm="ortho"), s.r2, s.i2, s.b2)
            return s.h(s.o((e + torch.fft.irfft(z, n=c.L, dim=1, norm="ortho")).flatten(1)))
        if s.v == "film":
            k = torch.einsum("blc,lk->bck", x, s.P)
            return s.h(s.o(torch.einsum("bck,ckj->bcj", k, s.w).flatten(1)))
        F = torch.fft.rfft(x, dim=1) * torch.view_as_complex(s.g.contiguous())
        s.gain = torch.view_as_complex(s.g.contiguous()).abs()[0, :, 0]
        return s.h(s.o(torch.fft.irfft(F, n=c.L, dim=1).flatten(1)))


# ==================================================================== state space and continuous time
class MambaB(nn.Module):
    """Selective state space block."""

    def __init__(s, d, st=8, p=0.):
        super().__init__()
        s.i, s.cv = nn.Linear(d, 4 * d), nn.Conv1d(2 * d, 2 * d, 3, padding=2, groups=2 * d)
        s.A = nn.Parameter(torch.log(torch.arange(1, st + 1).float()).repeat(2 * d, 1))
        s.x, s.t, s.D, s.o, s.n, s.p, s.st = nn.Linear(2 * d, 2 * st + max(4, d // 8)), nn.Linear(max(4, d // 8), 2 * d), nn.Parameter(torch.ones(2 * d)), nn.Linear(2 * d, d), nn.LayerNorm(d), nn.Dropout(p), st

    def forward(s, x):
        u, g = s.i(s.n(x)).chunk(2, -1)
        u = Fn.silu(s.cv(u.transpose(1, 2))[..., :x.shape[1]].transpose(1, 2))
        B, C, dt = torch.split(s.x(u), [s.st, s.st, s.t.in_features], -1)
        dt = Fn.softplus(s.t(dt))[..., None]
        A = -torch.exp(s.A)
        Ad, Bd = torch.exp(dt * A), dt * B[:, :, None]
        h, O = u.new_zeros(len(x), u.shape[2], s.st), []
        U = Bd * u[..., None]
        for t in range(x.shape[1]):
            h = Ad[:, t] * h + U[:, t]
            O.append((h * C[:, t, None]).sum(-1))
        return x + s.p(s.o((torch.stack(O, 1) + u * s.D) * Fn.silu(g)))


class S4D(nn.Module):
    """Diagonal state space layer: a long convolution whose kernel comes from a linear system."""

    def __init__(s, d, st=16, p=0.):
        super().__init__()
        s.ld = nn.Parameter(torch.rand(d) * 3 - 4)
        s.a, s.b = nn.Parameter(torch.log(.5 * torch.ones(d, st))), nn.Parameter(math.pi * torch.arange(st).float().repeat(d, 1))
        s.C, s.D = nn.Parameter(torch.randn(d, st, 2) * .5), nn.Parameter(torch.randn(d))
        s.n, s.o, s.p = nn.LayerNorm(d), nn.Linear(d, 2 * d), nn.Dropout(p)

    def forward(s, x):
        L = x.shape[1]
        dt = torch.exp(s.ld)[:, None]
        A = (-torch.exp(s.a) + 1j * s.b) * dt
        C = torch.view_as_complex(s.C) * (torch.exp(A) - 1) / ((-torch.exp(s.a) + 1j * s.b))
        K = 2 * torch.einsum("ds,dsl->dl", C, torch.exp(A[..., None] * torch.arange(L, device=x.device))).real
        u = s.n(x).transpose(1, 2)
        y = torch.fft.irfft(torch.fft.rfft(u, 2 * L) * torch.fft.rfft(K, 2 * L), 2 * L)[..., :L] + s.D[:, None] * u
        return x + s.p(Fn.glu(s.o(Fn.gelu(y.transpose(1, 2))), -1))


class Ssm(nn.Module):
    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        s.i = nn.Linear(c.L if c.v == "sm" else c.C, d)
        K = {"mamba": MambaB, "s4d": S4D, "sm": MambaB, "bi": MambaB}[c.v]
        s.B = nn.ModuleList([K(d, p=c.p) for _ in range(c.n)])
        s.R = nn.ModuleList([K(d, p=c.p) for _ in range(c.n)]) if c.v in ("sm", "bi") else None
        s.N, s.h = nn.LayerNorm(d), Head(c, d)

    def forward(s, x, f):
        h = s.i(x.transpose(1, 2) if s.c.v == "sm" else x)
        for i, b in enumerate(s.B):
            h = b(h) if s.R is None else (b(h) + s.R[i](h.flip(1)).flip(1)) / 2
        return s.h(s.N(h[:, 0] if s.c.v == "sm" else h[:, -1]))


class Ode(nn.Module):
    """Neural differential equation, liquid cells, continuous-time recurrent network, Koopman operator."""

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        if c.v in ("ltc", "cfc", "ct"):
            s.R, s.h = Rec(c.v, c.C, d, c.n, p=c.p), Head(c, d)
            return
        if c.v == "koop":                                                       # a linear system in a learned space
            s.w = max(2, min(c.s if c.s > 1 else 4, c.L // 3))
            s.e, s.g, s.A = mlp(s.w * c.C, d, max(4, d // 4), "tanh", c.p, c.n), mlp(max(4, d // 4), d, c.O, "tanh"), nn.Parameter(torch.eye(max(4, d // 4)) * .95 + .02 * torch.randn(max(4, d // 4), max(4, d // 4)))
            s.b = mlp(max(4, d // 4), d, c.C, "tanh")
            return
        s.E = nn.GRU(c.C, d, batch_first=True)
        s.f, s.o = nn.Sequential(nn.Linear(d, d), nn.Tanh(), nn.Linear(d, d), nn.Tanh()), nn.Linear(d, c.O)

    def forward(s, x, f):
        c = s.c
        if c.v in ("ltc", "cfc", "ct"):
            s.hid = s.R(x)
            return s.h(s.hid[:, -1])
        if c.v == "koop":
            W = x.unfold(1, s.w, 1).flatten(2)
            Z = s.e(W)
            s.aux = .3 * (Fn.mse_loss(Z[:, :-1] @ s.A, Z[:, 1:]) + Fn.mse_loss(s.b(Z), x[:, s.w - 1:]))
            z, o = Z[:, -1], []
            for _ in range(c.H):
                z = z @ s.A
                o.append(s.g(z))
            return torch.stack(o, 1)
        h, o = s.E(x)[0][:, -1], []
        for _ in range(c.H):                                                    # Runge and Kutta, one period at a time
            k1 = s.f(h)
            k2 = s.f(h + .5 * k1)
            k3 = s.f(h + .5 * k2)
            h = h + (k1 + 2 * k2 + 2 * k3 + s.f(h + k3)) / 6
            o.append(s.o(h))
        return torch.stack(o, 1)


# ==================================================================== networks with their own likelihood or generator
class DeepAr(nn.Module):
    """Autoregressive network with a likelihood. draw: simulated futures."""
    own = True

    def __init__(s, c):
        super().__init__()
        s.c, d = c, c.d
        s.R = nn.LSTM(c.C + c.K, d, c.n, batch_first=True, dropout=c.p if c.n > 1 else 0)
        s.o = nn.Linear(d, {"gauss": 2, "t": 3, "mix": 9, "state": 4}[c.v])

    def nll(s, q, y):
        v = s.c.v
        if v == "mix":
            w, m, l = q.chunk(3, -1)
            sd = Fn.softplus(l) + .02
            return -torch.logsumexp(torch.log_softmax(w, -1) - .5 * ((y[..., None] - m) / sd) ** 2 - torch.log(sd) - .919, -1)
        sd = Fn.softplus(q[..., 1]) + .02
        if v == "t":
            return -torch.distributions.StudentT(2.1 + Fn.softplus(q[..., 2]), q[..., 0], sd).log_prob(y)
        return .5 * ((y - q[..., 0]) / sd) ** 2 + torch.log(sd) + .919

    def inp(s, x, f, y):
        """Inputs shifted by one period: the last value, the other channels of the last known period, the predictors of the period."""
        c = s.c
        P = [x[:, :-1]]
        yy = torch.cat([x[:, -1:, 0], torch.nan_to_num(y[:, :-1])], 1) if c.H > 1 else x[:, -1:, 0]
        Z = x[:, -1:].expand(-1, c.H, -1).clone()
        Z[..., 0] = yy
        u = torch.cat([P[0], Z], 1)
        if c.K:
            u = torch.cat([u, torch.cat([x.new_zeros(len(x), c.L - 1, c.K), f], 1)], -1)
        return u

    def loss(s, x, f, y):
        if s.c.v == "state":
            return s.kf(x, f, y)[0]
        q = s.o(s.R(s.inp(x, f, y))[0])
        t = torch.cat([x[:, 1:, 0], y], 1)
        l = s.nll(q, torch.nan_to_num(t))
        w = torch.cat([torch.full_like(x[:, 1:, 0], .3), torch.isfinite(y).float()], 1)
        return (l * w).sum() / w.sum()

    def kf(s, x, f, y):
        """Deep state space: the network gives the variances and the damping of a local linear trend; the filter is exact."""
        c = s.c
        u = torch.cat([x, torch.cat([x.new_zeros(len(x), c.L, c.K)], -1)], -1) if c.K else x
        g = s.o(s.R(u)[0][:, -1])
        ql, qb, r = (Fn.softplus(g[:, i]) + .01 for i in (0, 1, 2))
        ph = torch.sigmoid(g[:, 3] + 1)
        a, b = x[:, 0, 0], torch.zeros(len(x), device=x.device)
        p11, p12, p22, L = torch.ones_like(a), torch.zeros_like(a), torch.ones_like(a) * .1, 0.
        for t in range(1, c.L):
            a, b = a + ph * b, ph * b
            p11, p12, p22 = p11 + 2 * ph * p12 + ph ** 2 * p22 + ql ** 2, ph * (p12 + ph * p22), ph ** 2 * p22 + qb ** 2
            F = p11 + r ** 2
            e = x[:, t, 0] - a
            L = L + .3 * .5 * (torch.log(F) + e ** 2 / F).mean() / c.L
            k1, k2 = p11 / F, p12 / F
            a, b = a + k1 * e, b + k2 * e
            p11, p12, p22 = p11 * (1 - k1), p12 * (1 - k1), p22 - k2 * p12
        M, V = [], []
        for h in range(c.H):
            a, b = a + ph * b, ph * b
            p11, p12, p22 = p11 + 2 * ph * p12 + ph ** 2 * p22 + ql ** 2, ph * (p12 + ph * p22), ph ** 2 * p22 + qb ** 2
            M.append(a)
            V.append(p11 + r ** 2)
        M, V = torch.stack(M, 1), torch.stack(V, 1)
        if y is not None:
            m = torch.isfinite(y).float()
            L = L + ((.5 * torch.log(V) + .5 * (torch.nan_to_num(y) - M) ** 2 / V) * m).sum() / m.sum().clamp(min=1)
        return L, M, V, (ql, qb, r, ph)

    @torch.no_grad()
    def draw(s, x, f, n):
        c = s.c
        if c.v == "state":
            _, M, V, s.sys = s.kf(x, f, None)
            return M[:, None] + torch.randn(len(x), n, c.H) * torch.sqrt(V)[:, None]
        x, f = x.repeat_interleave(n, 0), f.repeat_interleave(n, 0) if c.K else f
        u = x[:, :-1]
        if c.K:
            u = torch.cat([u, x.new_zeros(len(x), c.L - 1, c.K)], -1)
        S = s.R(u)[1]
        z, o = x[:, -1:].clone(), []
        for h in range(c.H):
            q, S = s.R(torch.cat([z, f[:, h:h + 1]], -1) if c.K else z, S)
            q = s.o(q[:, 0])
            if c.v == "mix":
                w, m, l = q.chunk(3, -1)
                j = torch.distributions.Categorical(logits=w).sample()[:, None]
                y = m.gather(1, j)[:, 0] + (Fn.softplus(l.gather(1, j)[:, 0]) + .02) * torch.randn(len(x))
            else:
                sd = Fn.softplus(q[:, 1]) + .02
                y = q[:, 0] + sd * (torch.distributions.StudentT(2.1 + Fn.softplus(q[:, 2])).sample() if c.v == "t" else torch.randn(len(x)))
            y = y.clamp(-50, 50)
            o.append(y)
            z = z.clone()
            z[:, 0, 0] = y
        return torch.stack(o, 1).view(-1, n, c.H)


class Gen(nn.Module):
    """Generators of whole paths, given the window: variational autoencoder, adversarial network, normalising flow, diffusion, flow matching."""
    own = True

    def __init__(s, c):
        super().__init__()
        s.c, d, H = c, c.d, c.H
        s.E = nn.GRU(c.C, d, batch_first=True)
        s.k = d + H * c.K + H
        s.m0 = nn.Linear(d + H * c.K, H)                                        # a direct forecast that the generator surrounds
        v = c.v
        if v == "vae":
            s.z = max(4, d // 8)
            s.q, s.g, s.ls = mlp(H + s.k, d, 2 * s.z, "gelu", c.p, c.n), mlp(s.z + s.k, d, H, "gelu", c.p, c.n), nn.Parameter(torch.zeros(H) - 1)
        elif v == "gan":
            s.z = max(4, d // 4)
            s.g, s.D = mlp(s.z + s.k, d, H, "gelu", c.p, c.n), mlp(H + s.k, d, 1, "leaky", 0, c.n)
        elif v == "flow":
            s.T = nn.ModuleList([mlp(H + s.k, d, 2 * H, "tanh", 0, 1) for _ in range(4)])
            s.lin = nn.Parameter(torch.zeros(H))
            for t in s.T:
                nn.init.zeros_(t[-1].weight)
                nn.init.zeros_(t[-1].bias)
        else:
            s.N = 50
            b = torch.linspace(1e-4, .2, s.N)
            s.register_buffer("b", b)
            s.register_buffer("ab", torch.cumprod(1 - b, 0))
            s.register_buffer("sd", torch.ones(H))
            s.e = mlp(H + s.k + 8, d, H, "silu", c.p, max(2, c.n))

    def cond(s, x, f):
        h = s.E(x)[0][:, -1]
        h = torch.cat([h, f.flatten(1)], -1) if s.c.K else h
        m = s.m0(h)
        return torch.cat([h, m], -1), m

    def tm(s, t):
        k = torch.arange(1, 5, device=t.device)
        return torch.cat([torch.sin(t[:, None] * k), torch.cos(t[:, None] * k)], -1)

    def fl(s, y, k):
        J = -s.lin.sum()
        for i, t in enumerate(s.T):
            m = (torch.arange(s.c.H, device=y.device) % 2 == i % 2).float() if s.c.H > 1 else torch.zeros(1, device=y.device)
            a, b = t(torch.cat([y * m, k], -1)).chunk(2, -1)
            a = torch.tanh(a) * (1 - m)
            y = y * torch.exp(-a) - b * (1 - m)
            J = J - a.sum(-1)
        return y * torch.exp(-s.lin), J

    def loss(s, x, f, y):
        k, m = s.cond(x, f)
        ok = torch.isfinite(y)
        y = torch.where(ok, torch.nan_to_num(y), m.detach())
        w = ok.float()
        base = (((y - m) ** 2) * w).sum() / w.sum().clamp(min=1)
        r, v = y - m.detach(), s.c.v
        if v == "vae":
            a, l = s.q(torch.cat([r, k], -1)).chunk(2, -1)
            l = l.clamp(-6, 4)
            z = a + torch.randn_like(a) * torch.exp(l / 2)
            g = s.g(torch.cat([z, k], -1))
            kl = .5 * (a ** 2 + torch.exp(l) - 1 - l).sum(-1).mean() / s.c.H
            return base + ((.5 * ((r - g) / torch.exp(s.ls)) ** 2 + s.ls) * w).mean() + kl
        if v == "gan":
            a, b = s.g(torch.cat([torch.randn(len(x), s.z), k], -1)), s.g(torch.cat([torch.randn(len(x), s.z), k], -1))
            if not hasattr(s, "od"):
                s.od = torch.optim.Adam(s.D.parameters(), 1e-3, betas=(.5, .9))
            if s.training and torch.is_grad_enabled():
                kd, fk = k.detach(), a.detach()
                s.od.zero_grad()
                q = torch.rand(len(x), 1)
                mid = (q * r + (1 - q) * fk).requires_grad_(True)
                gr = torch.autograd.grad(s.D(torch.cat([mid, kd], -1)).sum(), mid, create_graph=True)[0]
                (s.D(torch.cat([fk, kd], -1)).mean() - s.D(torch.cat([r, kd], -1)).mean() + 5 * ((gr.norm(2, -1) - 1) ** 2).mean()).backward()
                s.od.step()
            es = ((r - a).abs() + (r - b).abs() - (a - b).abs()).mul(w).mean()    # keeps the spread honest (energy score)
            return base + es - .1 * s.D(torch.cat([a, k], -1)).mean()
        if v == "flow":
            z, J = s.fl(r, k)
            return base + (.5 * z ** 2).mean() - J.mean() / s.c.H
        if v == "fm":
            t = torch.rand(len(x))
            e = torch.randn_like(r)
            u = s.e(torch.cat([(1 - t[:, None]) * e + t[:, None] * r, k, s.tm(3 * t)], -1))
            return base + (((u - (r - e)) ** 2) * w).mean()
        if s.training and torch.is_grad_enabled():
            s.sd = .97 * s.sd + .03 * ((r ** 2 * w).sum(0) / w.sum(0).clamp(min=1)).sqrt().detach().clamp(min=.02)
        t = torch.randint(0, s.N, (len(x),))
        e = torch.randn_like(r)
        A = s.ab[t][:, None]
        return base + (((s.clean(A.sqrt() * r + (1 - A).sqrt() * e, k, t) - r) ** 2) * w / s.sd ** 2 / (1 + A / (1 - A)).clamp(max=20) * 2).mean()

    def clean(s, r, k, t):
        """Guess of the path without noise: the answer for normal data plus what the network adds."""
        A = s.ab[t][:, None]
        q = A * s.sd ** 2 + 1 - A
        return A.sqrt() * s.sd ** 2 / q * r + (1 - A).sqrt() * s.sd / q.sqrt() * s.e(torch.cat([r / q.sqrt(), k, s.tm(3 * t / s.N)], -1))

    @torch.no_grad()
    def draw(s, x, f, n):
        k, m = s.cond(x, f)
        k, m, v, H = k.repeat_interleave(n, 0), m.repeat_interleave(n, 0), s.c.v, s.c.H
        if v == "vae":
            r = s.g(torch.cat([torch.randn(len(k), s.z), k], -1)) + torch.randn(len(k), H) * torch.exp(s.ls)
        elif v == "gan":
            r = s.g(torch.cat([torch.randn(len(k), s.z), k], -1))
        elif v == "flow":
            y = torch.randn(len(k), H) * torch.exp(s.lin)
            for i in range(len(s.T) - 1, -1, -1):
                q = (torch.arange(H) % 2 == i % 2).float() if H > 1 else torch.zeros(1)
                a, b = s.T[i](torch.cat([y * q, k], -1)).chunk(2, -1)
                a = torch.tanh(a) * (1 - q)
                y = (y + b * (1 - q)) * torch.exp(a)
            r = y
        elif v == "fm":
            r = torch.randn(len(k), H)
            for i in range(20):
                r = r + s.e(torch.cat([r, k, s.tm(torch.full((len(k),), 3 * i / 20))], -1)) / 20
        else:
            r = torch.randn(len(k), H)
            for t in range(s.N - 1, -1, -1):                                    # the network guesses the clean path; one step back towards it
                g = s.clean(r, k, torch.full((len(k),), t)).clamp(-20, 20)
                a1 = s.ab[t - 1] if t else torch.tensor(1.)
                r = (a1.sqrt() * s.b[t] * g + (1 - s.b[t]).sqrt() * (1 - a1) * r) / (1 - s.ab[t])
                if t:
                    r = r + (s.b[t] * (1 - a1) / (1 - s.ab[t])).sqrt() * torch.randn_like(r)
        return (m + r).view(-1, n, H)


class BayL(nn.Module):
    """Linear layer whose weights are normal distributions (Bayes by backprop)."""

    def __init__(s, a, b, pr=.3):
        super().__init__()
        s.m, s.r = nn.Parameter(torch.randn(b, a) * .3 / math.sqrt(a)), nn.Parameter(torch.full((b, a), -4.))
        s.b, s.pr = nn.Parameter(torch.zeros(b)), pr

    def forward(s, x):
        sd = Fn.softplus(s.r)
        s.kl = (torch.log(s.pr / sd) + (sd ** 2 + s.m ** 2) / (2 * s.pr ** 2) - .5).sum()
        return Fn.linear(x, s.m, s.b) + torch.sqrt(Fn.linear(x ** 2, sd ** 2) + 1e-10) * torch.randn(len(x), len(s.b))


class BayNet(nn.Module):
    """Bayesian network by variational inference. draw gives draws of weights and noise."""
    own = True

    def __init__(s, c):
        super().__init__()
        s.c, i = c, c.L * c.C + c.H * c.K
        D = [i] + [c.d] * c.n + [c.H]
        s.B, s.ls, s.nw = nn.ModuleList([BayL(a, b) for a, b in zip(D[:-1], D[1:])]), nn.Parameter(torch.zeros(c.H) - .5), 1

    def go(s, x, f):
        h = torch.cat([x.flatten(1), f.flatten(1)], -1) if s.c.K else x.flatten(1)
        for i, b in enumerate(s.B):
            h = b(h) if i == len(s.B) - 1 else torch.tanh(b(h))
        return h

    def loss(s, x, f, y):
        m = s.go(x, f)
        w = torch.isfinite(y).float()
        l = ((.5 * ((torch.nan_to_num(y) - m) / torch.exp(s.ls)) ** 2 + s.ls) * w).sum() / w.sum().clamp(min=1)
        return l + .1 * sum(b.kl for b in s.B) / (s.nw * s.c.H)

    @torch.no_grad()
    def draw(s, x, f, n, noise=True):
        o = torch.stack([s.go(x, f) for _ in range(n)], 1)
        return o + torch.randn_like(o) * torch.exp(s.ls) if noise else o


NETS = {"mlp": MlpNet, "nbeats": Beats, "nhits": Hits, "tide": Tide, "mixer": Mixer, "kan": Kan, "rec": RecNet, "xlstm": XLstm, "seq": Seq2, "deepar": DeepAr, "cnn": Cnn, "tcn": Tcn, "wavenet": WaveNet, "sci": Sci, "times": Times, "trans": Trans, "ets": EtsF, "auto": AutoF, "patch": Patch, "itr": ITr, "tft": Tft, "lin": Lin, "freq": Freq, "ssm": Ssm, "ode": Ode, "gen": Gen, "bay": BayNet}
