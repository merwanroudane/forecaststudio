"""Deep learning for one series: windows, scaling, training with early stopping, several networks, intervals, what the network looks at.
torch is loaded only when a network is used.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import types
import numpy as np
import pandas as pd
from scipy import stats
from . import arima as am
from .base import ModelError
from .fc import TAUS, B, F, Fc, I, S, method, seastest
from .mlf import SEARCH, _dec, search

QS = np.array([.025, .1, .25, .5, .75, .9, .975])
LOSS = {"huber": "Huber", "mse": "Squared errors", "mae": "Absolute errors", "logcosh": "Log-cosh", "q": "Quantiles (intervals from the network)", "gauss": "Normal likelihood (intervals from the network)", "t": "Student t likelihood (intervals from the network)"}
MODE = {"auto": "Choose from the series", "last": "Distance from the last value", "lev": "Level", "dif": "Changes", "sdif": "Seasonal changes"}
WARM = {"fine": "Go on learning from the last weights", "new": "Learn from zero at every date", "keep": "Keep the weights of the first date"}


class Windows:
    """All windows of a series: what the network sees and what it must say."""

    def __init__(self, z, d, H, L=0, mode="auto", cal=True, state=None):
        n, s = len(z), d.s
        sea = s > 1 and n > 3 * s
        if mode == "auto":
            strong = sea and seastest(np.diff(z), s) and am.nsdiffs(z, s)[0] and s > 24
            mode = "sdif" if strong else "last" if am.ndiffs(z)[0] else "lev"
        if mode == "sdif" and not sea:
            mode = "last"
        self.z, self.n, self.s, self.H, self.mode = z, n, s, H, mode
        self.off = s if mode == "sdif" else 1 if mode == "dif" else 0
        auto = (2 * s if s <= 24 and n >= 8 * s else s) if s > 1 else 12
        self.L = max(3, min(L or max(auto, 8 if s > 1 else 12), (n - self.off) // 3 if L else max(4, (n - self.off) // 4)))
        L = self.L
        w = z[self.off:] - z[:-self.off] if self.off else z.copy()
        self.w = np.r_[np.full(self.off, np.nan), w]
        X = np.vstack([d.X, d.Xf]) if d.X is not None and d.X.shape[1] else None
        t = np.arange(n + H)
        C = np.column_stack([np.sin(2 * np.pi * t / s), np.cos(2 * np.pi * t / s)]) if cal and sea else np.empty((n + H, 0))
        if X is not None:
            mx, sx = X[:n].mean(0), X[:n].std(0)
            X = (X - mx) / np.where(sx > 1e-12, sx, 1)
            C = np.hstack([X, C])
        self.C = C
        self.cn = ["The series"] + (list(d.xn) if X is not None else []) + (["Season, sin", "Season, cos"] if cal and sea else [])
        self.t = np.arange(L + self.off, n)                                    # first period to forecast of each window
        if len(self.t) < 10:
            raise ModelError("The series is too short for this window. Shorten the window or the horizon.")
        self.K = C.shape[1]
        self.fi = np.arange(X.shape[1], self.K) if X is not None and getattr(d, "past", False) else np.arange(self.K)
        self.Kf = len(self.fi)                                                 # inputs that are known in the future
        if state:
            self.m0, self.s0 = state
        else:
            V = self.raw(self.t)[..., 0]
            self.m0 = float(w.mean()) if mode == "lev" else 0.
            self.s0 = float(np.sqrt(np.mean((V - self.m0) ** 2))) or 1.

    def raw(self, t):
        L = self.L
        i = t[:, None] + np.arange(-L, 0)
        a = self.w[i]
        if self.mode == "last":
            a = a - self.z[t - 1][:, None]
        return np.concatenate([a[..., None], self.C[i]], -1)

    def x(self, t):
        a = self.raw(np.asarray(t))
        a[..., 0] = (a[..., 0] - self.m0) / self.s0
        return a.astype(np.float32), self.C[:, self.fi][np.asarray(t)[:, None] + np.arange(self.H)].astype(np.float32)

    def base(self, t):
        t = np.asarray(t)[:, None] + np.arange(self.H)
        if self.mode == "lev":
            return np.full(t.shape, self.m0)
        if self.mode == "sdif":
            h = np.arange(1, self.H + 1)
            return self.z[t - self.s * np.ceil(h / self.s).astype(int)]
        return np.repeat(self.z[t[:, :1] - 1], self.H, 1)

    def y(self, t, end=None):
        """Targets; what lies at or after `end` stays hidden."""
        i = np.asarray(t)[:, None] + np.arange(self.H)
        e = self.n if end is None else end
        v = np.where(i < e, self.z[np.minimum(i, self.n - 1)], np.nan)
        return ((v - self.base(t)) / self.s0).astype(np.float32)

    def up(self, v, t):
        return np.asarray(v, float) * self.s0 + self.base(t)


def outs(loss):
    return dict(O=len(QS), mid=3, loc=True) if loss == "q" else dict(O=2, mid=0, loc=False) if loss == "gauss" else dict(O=3, mid=0, loc=False) if loss == "t" else dict(O=1, mid=0, loc=False)


def lossf(o, y, kind):
    import torch
    import torch.nn.functional as Fn
    m = torch.isfinite(y)
    y = torch.where(m, y, torch.zeros_like(y))
    if kind == "q":
        e = y[..., None] - o
        q = torch.tensor(QS, dtype=o.dtype)
        l = torch.maximum(q * e, (q - 1) * e).mean(-1) * 2
    elif kind == "gauss":
        s = Fn.softplus(o[..., 1]) + .02
        l = .5 * ((y - o[..., 0]) / s) ** 2 + torch.log(s)
    elif kind == "t":
        l = -torch.distributions.StudentT(2.1 + Fn.softplus(o[..., 2]), o[..., 0], Fn.softplus(o[..., 1]) + .02).log_prob(y)
    else:
        e = y - o[..., 0]
        l = e ** 2 if kind == "mse" else e.abs() if kind == "mae" else torch.log(torch.cosh(e.clamp(-20, 20))) if kind == "logcosh" else Fn.huber_loss(o[..., 0], y, reduction="none")
    return (l * m).sum() / m.sum().clamp(min=1)


def cfg(W, o, net, var):
    c = types.SimpleNamespace(L=W.L, H=W.H, C=1 + W.K, K=W.Kf, d=int(o.get("d", 32)), n=int(o.get("n", 1)), p=float(o.get("p", .1)), act=o.get("act", "gelu"), v=var, s=W.s, cell=o.get("cell", "lstm"), heads=int(o.get("heads", 4)), ker=int(o.get("ker", 3)), g=int(o.get("g", 6)), pl=int(o.get("pl", 0)))
    c.__dict__.update(outs(o["loss"] if o.get("loss") else "huber"))
    if net in ("trans", "patch", "itr", "tft", "auto") or var == "trf":
        c.d = max(c.heads * 2, c.d // (2 * c.heads) * (2 * c.heads))
    if net == "times" or net == "ssm":
        c.d = min(c.d, 32)
    return c


def call(m, x, f, ph=None):
    """The network plus the direct effect of what is known about the future."""
    o = m(x, f, ph) if m.cyc else m(x, f)
    return o + m.fut(f) if m.fut is not None else o


def lossof(m, x, f, y, ph, kind):
    if getattr(m, "own", False):
        return m.loss(x, f, y)
    o = call(m, x, f, ph)
    return lossf(o, y, kind) + getattr(m, "aux", 0.)


def train(m, W, o, seed, warm=False, val=True, epochs=None, cb=lambda a: None):
    """Learns on all windows but the last ones, stops when those do not improve, then learns the last ones too."""
    import torch
    t = W.t
    n = len(t)
    nv = max(4, int(.2 * n)) if val and n >= 25 else 0
    cut = int(t[-nv]) if nv else None
    X, Fu = (torch.from_numpy(a) for a in W.x(t))
    Ya, ph = torch.from_numpy(W.y(t)), torch.from_numpy(t % max(W.s, 1))
    Y = torch.from_numpy(W.y(t[:n - nv], cut)) if nv else Ya
    N = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "rmsprop": torch.optim.RMSprop, "sgd": torch.optim.SGD, "radam": torch.optim.RAdam, "nadam": torch.optim.NAdam}[o["optim"]]
    lr = o["lr"] * (.3 if warm else 1)
    P = [p for k, p in m.named_parameters() if not k.startswith("D.") or not getattr(m, "own", False)]
    opt = N(P, lr=lr, weight_decay=o["wd"])
    E = epochs or o["epochs"]
    g = torch.Generator().manual_seed(seed)
    if hasattr(m, "nw"):
        m.nw = n
    bs = int(o["batch"])
    hist, best, keep, bad, ne = [], np.inf, None, 0, 0

    def epoch(n_, Y_, op):
        m.train()
        L = 0.
        for i in torch.randperm(n_, generator=g).split(bs):
            if len(i) < 2:
                continue
            x = X[i]
            if o["jit"] > 0:
                x = x.clone()
                x[..., 0] += o["jit"] * torch.randn(x.shape[:2], generator=g)
            op.zero_grad()
            l = lossof(m, x, Fu[i], Y_[i], ph[i], o.get("loss"))
            if not torch.isfinite(l):
                continue
            l.backward()
            torch.nn.utils.clip_grad_norm_(P, 1.)
            op.step()
            L += float(l.detach()) * len(i) / n_
        return L
    for e in range(E):
        for q in opt.param_groups:
            q["lr"] = lr * (.5 * (1 + np.cos(np.pi * e / E)) * .95 + .05) * min(1, (e + 1) / 3)
        a = epoch(n - nv, Y, opt)
        if nv:
            m.eval()
            with torch.no_grad(), torch.random.fork_rng():
                torch.manual_seed(7)
                v = float(lossof(m, X[-nv:], Fu[-nv:], Ya[-nv:], ph[-nv:], o.get("loss")))
            hist.append((a, v))
            if v < best - 1e-5:
                best, bad, ne = v, 0, e + 1
                keep = {k: p.detach().clone() for k, p in m.state_dict().items()}
            else:
                bad += 1
                if bad >= o["pat"]:
                    break
        else:
            hist.append((a, np.nan))
        cb((e + 1) / E)
    if keep is not None:
        m.load_state_dict(keep)
        m.eval()
        spread(m, W, t[-nv:], Ya[-nv:].numpy(), o.get("loss"))
        if o["full"]:
            op = N(P, lr=lr * .4, weight_decay=o["wd"])
            for _ in range(max(2, ne // 5)):
                epoch(n, Ya, op)
    m.eval()
    return hist, ne or E, best


def spread(m, W, t, Y, kind):
    """How much wider the outcomes of the validation windows are than the network says: the intervals are widened by it."""
    if getattr(m, "own", False):
        Z = raw(m, W, t, 60, 11)
        a, s = Z.mean(1), Z.std(1)
    elif kind in ("q", "gauss", "t"):
        o = raw(m, W, t)
        q = np.array([quantiles_of(v, kind) for v in o])
        i, j = np.searchsorted(TAUS, .1), np.searchsorted(TAUS, .9)
        a, s = q[..., len(TAUS) // 2], (q[..., j] - q[..., i]) / (stats.norm.ppf(TAUS[j]) - stats.norm.ppf(TAUS[i]))
    else:
        return
    z = (Y - a) / np.maximum(s, 1e-6)
    m.cal = float(np.clip(np.sqrt(np.nanmean(np.clip(z, -8, 8) ** 2)), 1., 5.))


def make(W, o, net, var, seed):
    import torch
    from . import nets
    torch.manual_seed(seed)
    m = nets.NETS[net](cfg(W, o, net, var))
    m.cyc = net == "lin" and var == "cycle"
    m.fut, m.cal = None, 1.
    if W.Kf and not getattr(m, "own", False):
        m.fut = torch.nn.Linear(W.Kf, m.c.O, bias=False)
        torch.nn.init.zeros_(m.fut.weight)
    return m


def raw(m, W, t, n=300, seed=1):
    """Output of a network in learned units: windows x horizons x outputs, or draws for networks with a likelihood."""
    import torch
    x, f = (torch.from_numpy(a) for a in W.x(t))
    with torch.no_grad():
        if getattr(m, "own", False):
            torch.manual_seed(seed)
            return m.draw(x, f, n).numpy()
        return call(m, x, f, torch.from_numpy(np.asarray(t) % max(W.s, 1))).numpy()


def quantiles_of(o, kind):
    """H x outputs to H x TAUS, in learned units."""
    if kind == "q":
        o = np.maximum.accumulate(o, 1)
        z = stats.norm.ppf(QS)
        g = stats.norm.ppf(TAUS)
        r = []
        for a in o:
            v = np.interp(g, z, a)
            lo, hi = (a[1] - a[0]) / (z[1] - z[0]), (a[-1] - a[-2]) / (z[-1] - z[-2])
            r.append(np.where(g < z[0], a[0] + lo * (g - z[0]), np.where(g > z[-1], a[-1] + hi * (g - z[-1]), v)))
        return np.array(r)
    s = np.logaddexp(0, o[:, 1]) + .02
    if kind == "gauss":
        return o[:, :1] + s[:, None] * stats.norm.ppf(TAUS)
    return o[:, :1] + s[:, None] * np.array([stats.t.ppf(TAUS, 2.1 + np.logaddexp(0, v)) for v in o[:, 2]])


def dlrun(net, y, H, d, o, var):
    import torch
    old = torch.get_num_threads()
    torch.set_num_threads(min(2, old) or 1)
    try:
        return _run(net, np.asarray(y, float), H, d, dict(o), var)
    finally:
        torch.set_num_threads(old)


SP = {"d": (8, 96, "int"), "n": (1, 3, "int"), "lr": (3e-4, 2e-2, "log"), "p": (0., .4, "num")}


def _run(net, y, H, d, o, var):
    st = d.state if isinstance(d.state, dict) and d.state.get("dl") else None
    own = net in ("deepar", "gen", "bay")
    kind = None if own else o["loss"]
    if own:
        o["loss"] = None
        if net == "deepar" and o["mode"] == "dif":
            o["mode"] = "last"
    T, sp = None, {k: v for k, v in SP.items() if k in o}
    if st:
        o |= st["opts"]
    W = Windows(y, d, H, o["L"], o["mode"] if not st else st["mode"], o["cal"], st["scale"] if st and o["warm"] != "new" else None)
    if st and o["warm"] != "new" and W.L != st["L"]:
        W = Windows(y, d, H, st["L"], st["mode"], o["cal"], st["scale"])
    if not st and o.get("tune", "no") != "no":
        def f(u):
            q = o | _dec(u, sp)
            m = make(W, q, net, var, d.seed)
            return train(m, W, q | {"full": False, "pat": min(o["pat"], 10)}, d.seed, epochs=min(o["epochs"], 60))[2]
        u, T = search(f, len(sp), o["tune"], o["trials"], d.rng(), lambda a: d.cb(.5 * a))
        o |= _dec(u, sp)
    if own:
        o["nets"] = min(o["nets"], 3)
    M, HI, EP = [], [], []
    for j in range(max(1, int(o["nets"]))):
        s = d.seed * 100 + j
        m = make(W, o, net, var, s)
        if st and o["warm"] != "new":
            m.load_state_dict(st["w"][j % len(st["w"])])
            if o["warm"] == "fine":
                train(m, W, o | {"full": False}, s, True, False, max(3, min(12, st["ep"] // 4)))
            m.eval()
            m.cal = st["cal"][j % len(st["w"])]
            HI.append([]), EP.append(st["ep"])
        else:
            h, e, _ = train(m, W, o, s, cb=lambda a: d.cb((j + a) / o["nets"]))
            HI.append(h), EP.append(e)
        M.append(m)
    t1 = np.array([W.n])
    q = pt = None
    if own:
        n = max(100, int(o.get("draws", 1000)) // len(M))
        Z = [W.up(raw(m, W, t1, n, d.seed + j)[0], np.repeat(t1, n)) for j, m in enumerate(M)]
        P = np.vstack([z.mean(0) + m.cal * (z - z.mean(0)) for m, z in zip(M, Z)])
        lo, hi = y.min() - 3 * np.ptp(y), y.max() + 3 * np.ptp(y)
        P = np.clip(P, lo, hi)
        mean, mem, paths = P.mean(0), [z.mean(0) for z in Z], P
        F1 = np.mean([W.up(raw(m, W, W.t, 20, 3).mean(1), W.t) for m in M[:1]], 0)
    else:
        R = np.array([raw(m, W, t1)[0] for m in M])
        mid = outs(kind)["mid"]
        mem = [W.up(r[:, mid][None], t1)[0] for r in R]
        lo, hi = y.min() - 3 * np.ptp(y), y.max() + 3 * np.ptp(y)
        mean, paths = np.clip(np.median(mem, 0) if len(mem) > 2 else np.mean(mem, 0), lo, hi), None
        if kind in ("q", "gauss", "t"):
            q = np.mean([(lambda v: v[:, len(TAUS) // 2:len(TAUS) // 2 + 1] + m.cal * (v - v[:, len(TAUS) // 2:len(TAUS) // 2 + 1]))(quantiles_of(r, kind)) for m, r in zip(M, R)], 0)
            q = np.maximum.accumulate(W.up(q.T, np.repeat(t1, len(TAUS))).T, 1)
        F1 = np.mean([W.up(raw(m, W, W.t)[..., mid], W.t) for m in M], 0)
    fit = np.full(len(y), np.nan)
    fit[W.t] = F1[:, 0]
    if d.show:
        try:
            pt = say(net, var, M, W, o, HI, EP, mem, T, sp, kind, own, d)
        except (RuntimeError, ValueError, IndexError):
            pt = []
    say_ = {"lev": "the level", "last": "distances from the last value", "dif": "changes", "sdif": "seasonal changes"}[W.mode]
    return Fc(mean, paths=paths, q=q, fit=fit, k=min(20, W.L // 2 + 2), label=f"window of {W.L} periods, learns {say_}" + (f", {len(M)} networks" if len(M) > 1 else ""), parts=pt or [], state=dict(dl=1, w=[m.state_dict() for m in M], cal=[m.cal for m in M], ep=int(np.mean(EP)), scale=(W.m0, W.s0), L=W.L, mode=W.mode, opts={k: o[k] for k in sp} if T else {}))


# ==================================================================== what the network has learned
def say(net, var, M, W, o, HI, EP, mem, T, sp, kind, own, d):
    import torch
    m, c, pt = M[0], M[0].c, []
    n = len(W.t)
    nv = max(4, int(.2 * n)) if n >= 25 else 0
    mid = 0 if own else outs(kind)["mid"]
    pr = lambda t: raw(m, W, t, 60, 5).mean(1) if own else raw(m, W, t)[..., mid]
    Y = W.y(W.t)
    P = pr(W.t)
    r2 = lambda a, b: 1 - np.nanmean((a - b) ** 2) / np.nanvar(a)
    np_ = sum(p.numel() for p in m.parameters())
    v = [h for h in HI if h]
    row = [["Weights of one network", np_], ["Windows to learn from", n], ["Length of the window", W.L], ["Channels", ", ".join(W.cn)], ["Epochs until the best validation", ", ".join(map(str, EP))], ["Weights per window", np_ / n], ["R² of what is learned, all windows", r2(Y, P)]]
    if M[0].cal > 1.001:
        row.append(["Intervals widened, from the validation windows", ", ".join(f"{q.cal:.2f} times" for q in M)])
    if v and nv:
        b = [min(q[1] for q in h) for h in v]
        row.append(["Best validation loss, each network", ", ".join(f"{q:.3g}" for q in b)])
    pt.append(("table", pd.DataFrame([[a, b if isinstance(b, str) else f"{b:,.4g}" if isinstance(b, float) else f"{b:,}"] for a, b in row], columns=["Item", "Value"]), "The network and its training", "Many more weights than windows are usual. Early stopping, dropout and the mean of several networks keep the network from memorising."))
    if v:
        D = {}
        for j, h in enumerate(v[:3]):
            nm = f", network {j + 1}" if len(v) > 1 else ""
            D["Learning" + nm] = [q[0] for q in h]
            if nv:
                D["Validation" + nm] = [q[1] for q in h]
        k = max(map(len, D.values()))
        pt.append(("curves", np.arange(1, k + 1), {a: np.r_[b, np.full(k - len(b), np.nan)] for a, b in D.items()}, "Learning curves", "Epoch", "Loss"))
        if nv and len(v[0]) > 5:
            a, b = v[0][EP[0] - 1]
            if b > 2.5 * max(a, 1e-9) and a > 0:
                pt.append(("note", "The validation loss is far above the learning loss: the network starts to memorise. Try fewer units, more dropout or a shorter window.", "warning"))
    if len(mem) > 1 and W.H > 1:
        pt.append(("fan", {f"Network {j + 1}": q for j, q in enumerate(mem[:8])} | {"Together": np.median(mem, 0)}, "Forecasts of the single networks", "They differ only in their random start. A wide spread means that the data do not pin the network down."))
    pt.append(("table", pd.DataFrame([[k.split(".")[0], " × ".join(map(str, p.shape)), p.numel()] for k, p in m.named_parameters()], columns=["Part", "Shape", "Weights"]).groupby("Part", sort=False).agg({"Shape": lambda q: "; ".join(list(q)[:4]) + (" …" if len(q) > 4 else ""), "Weights": "sum"}).reset_index(), "Parts of the network"))
    # influence of the past: integrated gradients
    x, f = (torch.from_numpy(a) for a in W.x([W.n]))
    G = min(W.H, 12)
    hs = np.unique(np.linspace(0, W.H - 1, G).astype(int))
    if not own:
        a = (torch.arange(1, 17).float() / 16)[:, None, None]
        xs = (x * a).requires_grad_(True)
        fs, ph = f.expand(16, -1, -1), torch.full((16,), W.n % max(W.s, 1))
        torch.manual_seed(1)
        out = call(m, xs, fs, ph)
        I_ = []
        for h in hs:
            g = torch.autograd.grad(out[:, h, mid].sum(), xs, retain_graph=True)[0]
            I_.append((g.mean(0) * x[0]).detach().numpy() * W.s0)
        I_ = np.array(I_)
        if W.L <= 60 and len(hs) > 1:
            pt.append(("heat", I_[..., 0], [str(W.L - i) for i in range(W.L)], [f"Horizon {h + 1}" for h in hs], "What each past period adds to the forecast (integrated gradients)", "Effect"))
        pt.append(("bar", [f"{W.L - i} period{'s' if W.L - i > 1 else ''} ago" for i in np.argsort(-np.abs(I_[..., 0]).mean(0))[:12]], np.abs(I_[..., 0]).mean(0)[np.argsort(-np.abs(I_[..., 0]).mean(0))[:12]], "The past periods that move the forecast most", "Mean absolute effect"))
    # shuffled channels
    tv = W.t[-max(nv, 10):]
    if W.K:
        X, Fu = W.x(tv)
        y_ = W.y(tv)
        g = np.random.default_rng(1)

        def loss(X, Fu):
            with torch.no_grad():
                if own:
                    torch.manual_seed(5)
                    q = m.draw(torch.from_numpy(X), torch.from_numpy(Fu), 40).mean(1).numpy()
                else:
                    q = call(m, torch.from_numpy(X), torch.from_numpy(Fu), torch.from_numpy(tv % max(W.s, 1)))[..., mid].numpy()
            return np.nanmean((q - y_) ** 2)
        b0, R = loss(X, Fu), []
        for j in range(1 + W.K):
            e = []
            for _ in range(5):
                A, B_ = X.copy(), Fu.copy()
                i = g.permutation(len(X))
                A[..., j] = A[i][..., j]
                if j and j - 1 in W.fi:
                    k_ = int(np.flatnonzero(W.fi == j - 1)[0])
                    B_[..., k_] = B_[i][..., k_]
                e.append(loss(A, B_))
            R.append(100 * (np.mean(e) / b0 - 1))
        k = np.argsort(R)[::-1]
        pt.append(("bar", [W.cn[j] for j in k], np.array(R)[k], "Rise of the error when an input is shuffled, %", "%"))
    # inside
    if not own:
        with torch.no_grad():
            (m(x, f, torch.tensor([W.n % max(W.s, 1)])) if m.cyc else m(x, f))
    ag = [f"{W.L - i}" for i in range(W.L)]
    if getattr(m, "att", None) is not None:
        w = m.att[0].numpy()
        if len(w) == W.L:
            pt.append(("curves", np.arange(-W.L, 0), {"Weight": w}, "Attention: where the network looks for this forecast", "Period, 0 is the first to forecast", "Weight"))
    w = getattr(m, "att2", None)
    if w is not None:
        w = w[0].detach().numpy()
        if w.shape[0] <= 60 and w.shape[1] <= 60:
            rw = [f"Horizon {i + 1}" for i in range(W.H)] if w.shape[0] == W.H and net in ("tft", "seq", "trans") and not (net == "trans" and var in ("enc", "dec", "log", "local", "pyr")) else [f"{i + 1}" for i in range(w.shape[0])]
            cl = ag if w.shape[1] == W.L else [f"{i + 1}" for i in range(w.shape[1])]
            pt.append(("heat", w, cl, rw, "Attention weights for this forecast" + ("" if w.shape[1] == W.L else ", by piece of the window"), "Weight"))
    if getattr(m, "parts", None) and W.H > 1:
        D = {k: np.asarray(v[0].detach().numpy() if hasattr(v, "detach") else v, float).ravel() * W.s0 for k, v in m.parts.items()}
        pt.append(("curves", np.arange(1, W.H + 1), D, "The forecast, taken apart by the network", "Horizon", "Contribution"))
    for q, tt in (("chan", "Weights of the inputs"), ("chanf", "Weights of the inputs known in advance")):
        w = getattr(m, q, None)
        if w is not None:
            w = w[0].numpy()
            w = w.mean(0) if w.ndim == 2 else w
            nm = W.cn if len(w) == len(W.cn) else [W.cn[1 + i] for i in W.fi] if len(w) == W.Kf else ["Time"] * len(w)
            k = np.argsort(-w)
            pt.append(("bar", [nm[i] for i in k], w[k], tt, "Weight"))
    w = getattr(m, "chan2", None)
    if w is not None and w.shape[-1] == len(W.cn) and len(W.cn) > 1:
        w = w[0].detach().numpy()
        pt.append(("heat", w, W.cn, W.cn if w.shape[0] == len(W.cn) else ["The series"], "Attention between the inputs", "Weight"))
    w = getattr(m, "lagw", None)
    if w is not None:
        i, a = w[0][0].detach().numpy(), w[1][0].detach().numpy()
        k = np.argsort(-a)
        pt.append(("bar", [f"Shift of {i[j]} periods" for j in k], a[k], "Shifts at which the series repeats itself, found by the network", "Weight"))
    if getattr(m, "gain", None) is not None:
        g = m.gain.detach().numpy()
        pt.append(("curves", np.arange(len(g)) / W.L, {"Gain": g}, "The filter that was learned", "Frequency, cycles per period", "Gain"))
    if getattr(m, "periods", None):
        pt.append(("table", pd.DataFrame({"Period length": m.periods}), "Period lengths into which the window was folded"))
    if var == "koop":
        pt.append(("roots", np.linalg.eigvals(m.A.detach().numpy()), [], "Eigenvalues of the Koopman operator"))
    if getattr(m, "sys", None) is not None:
        pt.append(("table", pd.DataFrame([["Std. deviation of the level shocks", float(m.sys[0][0]) * W.s0], ["Std. deviation of the slope shocks", float(m.sys[1][0]) * W.s0], ["Std. deviation of the noise", float(m.sys[2][0]) * W.s0], ["Damping of the slope", float(m.sys[3][0])]], columns=["Quantity", "Value"]), "The state space model that the network chose for this window"))
    if net == "kan":
        b = m.B[0]
        g = torch.linspace(-2, 2, 41)
        with torch.no_grad():
            z = torch.zeros(41, b.l.in_features)
            s = (b.w.abs().sum(-1) + b.l.weight.T.abs()).sum(1).numpy()
            D = {}
            for j in np.argsort(-s)[:4]:
                A = z.clone()
                A[:, j] = g
                n_, b.n = b.n, torch.nn.Identity()
                q = (b(A) - b(z)).numpy()
                b.n = n_
                i = np.argmax(np.ptp(q, 0))
                L, C = divmod(int(j), c.C)
                D[f"{W.cn[C]}, {W.L - L} periods ago"] = (g.numpy(), q[:, i])
        pt.append(("ale", D, "Functions learned on the strongest edges", "Input in standardised units."))
    if T:
        t = pd.DataFrame([{**{k: (f"{w:.4g}" if isinstance(w, float) else str(w)) for k, w in _dec(u, sp).items()}, "Validation loss": e} for e, u in sorted(T, key=lambda q: q[0])[:10]]).rename(columns={"d": "Units", "n": "Layers", "lr": "Learning rate", "p": "Dropout"})
        pt.append(("table", t, f"Best settings of {len(T)} that were tried", "In the test period the settings chosen at the first date are kept."))
        pt.append(("line", np.arange(1, len(T) + 1), np.minimum.accumulate([q[0] for q in T]), "Best validation loss so far", "Settings tried", "Loss"))
    return pt


# ==================================================================== weights as random quantities
def bayes(y, H, d, o):
    """Monte Carlo dropout, deep ensembles, stochastic weight averaging, Bayesian last layer, variational weights."""
    import torch
    how, base = o["how"], o["base"]
    net, var = {"mlp": ("mlp", "res"), "lstm": ("rec", "van"), "tcn": ("tcn", "tcn"), "patch": ("patch", "ci")}[base]
    if how == "vi":
        return dlrun("bay", y, H, d, o | {"act": "tanh"}, "a")
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        y = np.asarray(y, float)
        o = dict(o) | {"loss": "gauss" if how == "ens" else "mse", "cell": "lstm"}
        if how == "mc":
            o["p"] = max(o["p"], .1)
        W = Windows(y, d, H, o["L"], o["mode"], o["cal"])
        n = len(W.t)
        nv = max(4, int(.2 * n)) if n >= 25 else max(3, n // 5)
        J = o["nets"] if how == "ens" else 1
        st = d.state if isinstance(d.state, dict) and d.state.get("dl") else None
        M, HI, EP = [], [], []
        for j in range(J):
            m = make(W, o, net, var, d.seed * 100 + j)
            if st and o["warm"] != "new" and st["L"] == W.L and st["mode"] == W.mode:
                m.load_state_dict(st["w"][j])
                h, e = [], st["ep"]
                if o["warm"] == "fine":
                    train(m, W, o | {"full": False}, j, True, False, max(3, min(12, e // 4)))
            else:
                h, e, _ = train(m, W, o, d.seed * 100 + j, cb=lambda a: d.cb((j + a) / J))
            M.append(m), HI.append(h), EP.append(e)
        w0 = [{k: p.detach().clone() for k, p in m.state_dict().items()} for m in M]
        g = np.random.default_rng(d.seed)
        N = o["draws"]
        Y = W.y(W.t)
        t1 = np.array([W.n])
        res = np.concatenate([(Y - raw(m, W, W.t)[..., 0])[-nv:] for m in M[:1]])
        ns = np.sqrt(np.nanmean(res ** 2, 0))
        ns = np.where(np.isfinite(ns), ns, np.nanmean(ns))
        if how == "ens":
            R = np.array([raw(m, W, t1)[0] for m in M])
            i = g.integers(0, J, N)
            C, sd = R[i, :, 0], np.logaddexp(0, R[i, :, 1]) + .02
            ep, al = R[..., 0].std(0), np.sqrt(np.mean((np.logaddexp(0, R[..., 1]) + .02) ** 2, 0))
        elif how == "mc":
            x, f = (torch.from_numpy(a) for a in W.x(t1))
            M[0].train()
            torch.manual_seed(d.seed)
            with torch.no_grad():
                C = M[0](x.repeat(N, 1, 1), f.repeat(N, 1, 1))[..., 0].numpy()
            M[0].eval()
            sd, ep, al = ns[None], C.std(0), ns
        elif how == "swag":
            m, S1 = M[0], []
            q = o | {"optim": "sgd", "lr": o["lr"] * 3, "full": False}
            for k in range(20):
                train(m, W, q, k, True, False, 1)
                S1.append(torch.cat([p.detach().flatten() for p in m.parameters()]))
            Z = torch.stack(S1)
            mu, D = Z.mean(0), Z - Z.mean(0)
            C, r = [], torch.Generator().manual_seed(d.seed)
            for _ in range(60):
                v = mu + (D.std(0) * torch.randn(len(mu), generator=r) + (torch.randn(20, generator=r) @ D) / np.sqrt(19)) / np.sqrt(2)
                torch.nn.utils.vector_to_parameters(v, m.parameters())
                C.append(raw(m, W, t1)[0, :, 0])
            torch.nn.utils.vector_to_parameters(mu, m.parameters())
            C = np.array(C)
            sd, ep, al = ns[None], C.std(0), ns
            C = C[g.integers(0, len(C), N)]
        else:                                                                  # Bayesian regression on what the last layer sees
            m, K = M[0], []
            hk = m.h.l.register_forward_hook(lambda a, i, u: K.append(i[0].detach().numpy()))
            raw(m, W, W.t), raw(m, W, t1)
            hk.remove()
            A = np.hstack([K[0], np.ones((n, 1))]).astype(float)
            a1 = np.r_[K[1][0], 1.].astype(float)
            C, ep, al = np.empty((N, H)), np.empty(H), np.empty(H)
            for h in range(H):
                ok = np.isfinite(Y[:, h])
                Q, v = A[ok], Y[ok, h]
                w, V = np.linalg.eigh(Q.T @ Q)
                w, b, lam, s2 = np.maximum(w, 0), V.T @ (Q.T @ v), 1., float(np.var(v)) or 1.
                for _ in range(50):                                            # evidence decides prior and noise
                    be = b / (w + lam * s2)
                    gm = (w / (w + lam * s2)).sum()
                    e = v - Q @ (V @ be)
                    lam, s2 = gm / max(be @ be, 1e-9), max((e @ e) / max(ok.sum() - gm, 1), 1e-6)
                u = V.T @ a1
                ep[h], al[h] = np.sqrt((u ** 2 * s2 / (w + lam * s2)).sum()), np.sqrt(s2)
                C[:, h] = u @ be + ep[h] * g.normal(size=N)
            sd = al[None]
        P = C + sd * g.normal(size=(N, H))
        P = W.up(P, np.repeat(t1, N))
        fit = np.full(len(y), np.nan)
        fit[W.t] = np.mean([W.up(raw(m, W, W.t)[..., 0], W.t) for m in M], 0)[:, 0]
        pt = []
        if d.show:
            ep2, al2 = ep ** 2, al ** 2
            mem = [W.up(raw(m, W, t1)[..., 0], t1)[0] for m in M]
            pt = [("table", pd.DataFrame({"Horizon": np.arange(1, H + 1), "Std. deviation from the weights": ep * W.s0, "Std. deviation from the noise": al * W.s0, "Share of the weights, %": 100 * ep2 / (ep2 + al2)}), "Two kinds of uncertainty", "The first kind shrinks with more data; the second does not."),
                  ("curves", np.arange(1, H + 1), {"From the weights": ep * W.s0, "From the noise": al * W.s0, "Together": np.sqrt(ep2 + al2) * W.s0}, "Uncertainty by horizon", "Horizon", "Std. deviation")] if H > 1 else []
            try:
                pt += say(net, var, M, W, o, HI, EP, mem, None, {}, o["loss"], False, d)
            except (RuntimeError, ValueError, IndexError):
                pass
        nm = {"mc": "dropout kept on", "ens": f"{J} networks", "swag": "averaged weights", "lap": "Bayesian last layer"}[how]
        return Fc(P.mean(0), paths=P, fit=fit, k=min(20, W.L // 2 + 2), label=f"{nm}, window of {W.L} periods", parts=pt, state=dict(dl=1, w=w0, ep=int(np.mean(EP)), cal=[1.] * len(M), scale=(W.m0, W.s0), L=W.L, mode=W.mode, opts={}))
    finally:
        torch.set_num_threads(old)


# ==================================================================== registration
def common(d=32, n=1, p=.1, lr=.003, ep=100, own=False, nets=2):
    O = [I("L", "Window, periods", 0, 0, 400, "0: two seasons, or 12"), I("d", "Units", d, 4, 512, quick=max(8, d // 2), step=8), I("n", "Layers", n, 1, 8), F("p", "Dropout", p, 0., .8, step=.05)]
    if not own:
        O.append(S("loss", "Loss", LOSS))
    return O + [S("mode", "What is learned", MODE), B("cal", "Season indicators", True), F("lr", "Learning rate", lr, 1e-5, .1, step=.001), I("epochs", "Largest number of epochs", ep, 5, 2000, quick=max(20, ep // 3), deep=ep * 3, step=10), I("batch", "Windows per step", 32, 4, 512, step=8), I("pat", "Patience", 15, 2, 200, "Epochs without gain before the training stops", quick=8, deep=30), S("optim", "Optimiser", {"adamw": "AdamW", "adam": "Adam", "radam": "RAdam", "nadam": "NAdam", "rmsprop": "RMSprop", "sgd": "SGD"}), F("wd", "Weight decay", 1e-4, 0., .5, step=.001), F("jit", "Noise added to the inputs", 0., 0., 1., step=.05), I("nets", "Networks to average", nets, 1, 30, quick=1, deep=5), B("full", "Learn the last periods too, after the choice of the epochs", True), S("warm", "In the test period", WARM)] + [S("tune", "Search of the settings", SEARCH, "no", quick="no", deep="no"), I("trials", "Settings tried", 15, 4, 300, quick=8, deep=40)]


STEPS = ["Cut the series into windows: what the network sees, and what followed.", "Keep the last fifth of the windows for validation; nothing after its first date is used to learn.", "Train until the validation loss stops falling, then learn the last periods as well.", "Average several networks with other random starts.", "Forecast all horizons at once from the last window.", "Repeat from past dates; the network only goes on learning with what was known then."]


def dl(key, name, net, var, extra, ref, pk, desc, when, eq="", sens=None, fix=None, **kw):
    """var: name of the option that holds the architecture, or a fixed one."""
    own = net in ("deepar", "gen")
    O = list(extra) + common(own=own, **kw) + ([I("draws", "Simulated futures", 1000, 100, 20000, quick=400, step=100)] if own else [])

    @method(key, name, "dl", O, ref, pk, desc, when, STEPS, eq, dict(season=1, nonlin=1) | (dict(vol=1) if own else {}), 1, 40, 2, sens)
    def fn(y, H, d, o, net=net, var=var, fix=fix or {}):
        v = o.get(var, var)
        return dlrun(net, y, H, d, o | fix, v)
    return fn


V = lambda D, lab="Variant": S("v", lab, D)
CELL = {"lstm": "LSTM", "peep": "LSTM with peepholes", "cifg": "Coupled gates (CIFG)", "ln": "LSTM with layer norm", "janet": "Forget gate only (JANET)", "nested": "Nested LSTM"}
ARCH = {"van": "Stacked", "bi": "Bidirectional", "res": "With residual links", "att": "With attention", "biatt": "Bidirectional with attention", "tpa": "Temporal pattern attention (TPA)", "cnn": "CNN, then recurrent", "cnnbi": "CNN, bidirectional, attention", "conv": "ConvLSTM", "lstnet": "LSTNet: CNN-free, with seasonal skip and linear part", "ae": "Autoencoder first", "tcn": "TCN, then recurrent", "trf": "Recurrent, then transformer", "wav": "Wavelet-type split inside", "dil": "Dilated"}
HD = I("heads", "Heads", 4, 1, 16)
KER = I("ker", "Kernel length", 3, 2, 15)

dl("dlmlp", "Multilayer perceptron", "mlp", "v", [V({"res": "With residual links", "plain": "Plain", "glu": "Gated (GLU)", "skip": "Linear part plus network", "dense": "Every layer sees all layers"}), S("act", "Activation", {k: k for k in ("gelu", "relu", "tanh", "silu", "elu", "selu", "leaky", "softplus")})], "Rosenblatt (1958); Rumelhart, Hinton and Williams (1986); Zhang, Patuwo and Hu (1998)", "nnfor; neuralforecast MLP; torch", "A feed-forward network on the window", "A first network. It is fast and often as good as deeper ones on short series.", "ŷ = W₂ φ(W₁x + b₁) + b₂", ("v", ["res", "plain", "skip"]), n=2)
dl("dlnbeats", "N-BEATS", "nbeats", "v", [V({"int": "Interpretable: trend and season", "gen": "Generic", "x": "With predictors (NBEATSx)"})], "Oreshkin et al. (2020); Olivares et al. (2023)", "neuralforecast, darts", "Blocks that explain the past, pass on the rest and add up their forecasts", "Level, trend and season. It won against the M4 winner on the M4 data.", "ŷ = Σ_b V_f θ_b^f,  x_{b+1} = x_b − V_b θ_b^b", ("v", ["int", "gen", "x"]), d=64, n=2, p=0., lr=.002)
dl("dlnhits", "N-HiTS", "nhits", "a", [], "Challu et al. (2023)", "neuralforecast, darts", "N-BEATS with several resolutions and interpolation", "Long horizons.", "ŷ = Σ_ℓ interp(θ_ℓ)", d=64, n=2, p=.05, lr=.002)
dl("dltide", "TiDE", "tide", "a", [], "Das et al. (2023)", "darts, neuralforecast", "Dense encoder and decoder that use the known future of the predictors", "Series with promotions, prices or a calendar known in advance.", "ŷ_h = g(d_h, x̃_{t+h}) + linear(y)", d=64, p=.2)
dl("dltsmixer", "Mixing networks", "mixer", "v", [V({"ts": "TSMixer", "time": "TimeMixer, several scales", "softs": "SOFTS, star-shaped exchange"})], "Chen et al. (2023); Wang et al. (2024); Han et al. (2024)", "neuralforecast", "Mixes periods and inputs in turn, without attention", "Several predictors that act together.", "X ← X + MLP_time(X),  X ← X + MLP_feature(X)", ("v", ["ts", "time", "softs"]), n=2)
dl("dlkan", "Kolmogorov-Arnold network", "kan", "v", [V({"spline": "B-splines", "cheb": "Chebyshev polynomials", "rbf": "Radial functions (FastKAN)", "wav": "Wavelets", "fourier": "Fourier series"}), I("g", "Grid size", 6, 3, 20)], "Liu et al. (2024); Vaca-Rubio et al. (2024)", "pykan, neuralforecast KAN", "Learns a function on every edge instead of a weight", "When the effects of the lags are curved and should be seen.", "f(x) = Σ_q Φ_q(Σ_p φ_{qp}(x_p))", ("v", ["spline", "cheb", "rbf", "wav"]), p=.05)
dl("dlrnn", "Recurrent network", "rec", "v", [S("cell", "Cell", {"elman": "Elman", "jordan": "Jordan", "ind": "Independent (IndRNN)", "anti": "Antisymmetric", "sru": "Simple recurrent unit (SRU)", "qrnn": "Quasi-recurrent (QRNN)", "ct": "Continuous time"}), V({k: ARCH[k] for k in ("van", "bi", "res", "att", "dil", "cnn")}, "Architecture")], "Elman (1990); Jordan (1986); Li et al. (2018); Chang et al. (2017, 2019); Lei et al. (2018); Bradbury et al. (2017)", "neuralforecast RNN, DilatedRNN; keras", "The hidden state carries the past from period to period", "Short memory, or as a benchmark for LSTM and GRU.", "h_t = tanh(Wx_t + Uh_{t−1} + b)", ("cell", ["elman", "ind", "sru", "qrnn"]))
dl("dllstm", "LSTM and its variants", "rec", "v", [V(ARCH, "Architecture"), S("cell", "Cell", CELL)], "Hochreiter and Schmidhuber (1997); Gers and Schmidhuber (2000); Greff et al. (2017); Shi et al. (2015); Lai et al. (2018); Shih, Sun and Lee (2019); Moniz and Krueger (2017)", "keras, neuralforecast LSTM, wavelet LSTM packages", "Gates decide what the memory keeps, forgets and shows", "Long and uneven memory, nonlinear movements, enough data.", "c_t = f_t⊙c_{t−1} + i_t⊙c̃_t,  h_t = o_t⊙tanh(c_t)", ("v", ["van", "bi", "att", "cnn"]))
dl("dlgru", "GRU and its variants", "rec", "v", [V({k: v for k, v in ARCH.items() if k not in ("conv",)}, "Architecture"), S("cell", "Cell", {"gru": "GRU", "mgu": "Minimal gated unit (MGU)"})], "Cho et al. (2014); Chung et al. (2014); Zhou et al. (2016)", "keras, neuralforecast GRU", "Two gates instead of three: fewer weights than the LSTM", "As LSTM, on shorter samples.", "h_t = (1 − z_t)⊙h_{t−1} + z_t⊙h̃_t", ("v", ["van", "bi", "att", "cnn"]))
dl("dlxlstm", "xLSTM", "xlstm", "v", [V({"sm": "sLSTM and mLSTM blocks", "s": "sLSTM: exponential gates", "m": "mLSTM: matrix memory", "time": "xLSTMTime: trend and season first"})], "Beck et al. (2024); Alharthi and Mahmood (2024)", "xlstm, neuralforecast xLSTM", "The LSTM with exponential gates and a matrix memory", "As LSTM, with more memory.", "h_t = o_t⊙c_t/n_t,  c_t = f_t⊙c_{t−1} + e^{ĩ_t}⊙z_t", ("v", ["sm", "s", "m", "time"]))
dl("dlseq", "Encoder and decoder", "seq", "v", [V({"bah": "Additive attention (Bahdanau)", "ed": "Without attention", "luong": "Multiplicative attention (Luong)", "da": "Dual-stage attention (DA-RNN)", "mq": "Multi-horizon (MQ-RNN)"}), S("cell", "Cell", {"gru": "GRU", "lstm": "LSTM"})], "Sutskever, Vinyals and Le (2014); Bahdanau, Cho and Bengio (2015); Luong, Pham and Manning (2015); Qin et al. (2017); Wen et al. (2017)", "darts BlockRNN, gluonts MQRNN", "One network reads the past, another writes the future", "Horizons of several periods whose steps depend on each other.", "s_h = g(s_{h−1}, ŷ_{h−1}, c_h),  c_h = Σ_j α_{hj}h_j", ("v", ["ed", "bah", "luong", "mq"]))
dl("dldeepar", "DeepAR and deep state space", "deepar", "v", [V({"t": "DeepAR, Student t", "gauss": "DeepAR, normal", "mix": "Mixture density, three normals", "state": "Deep state space model"})], "Salinas et al. (2020); Bishop (1994); Rangapuram et al. (2018)", "gluonts, neuralforecast DeepAR, pytorch-forecasting", "A recurrent network that gives a distribution and simulates the future", "When the intervals matter as much as the forecast.", "y_t | y_{1:t−1} ~ ℓ(y | θ(h_t)),  h_t = LSTM(h_{t−1}, y_{t−1}, x_t)", ("v", ["t", "gauss", "state"]))
dl("dlcnn", "Convolutional network", "cnn", "v", [V({"cnn": "Convolution and pooling", "inc": "Several kernels at once (Inception)", "res": "Residual (ResNet)", "mq": "Multi-horizon (MQ-CNN)", "micn": "Local and global convolutions (MICN)"}), KER], "LeCun et al. (1998); Ismail Fawaz et al. (2020); Wen et al. (2017); Wang et al. (2023)", "tsai, gluonts MQCNN", "Filters look for short patterns wherever they occur", "Patterns that come back at any date.", "z = φ(K ∗ x)", ("v", ["cnn", "inc", "res", "micn"]), n=2)
dl("dltcn", "Temporal convolutional network", "tcn", "v", [V({"tcn": "Causal (TCN)", "bi": "In both directions", "gate": "Gated", "att": "With attention", "gru": "Followed by a GRU"}), KER], "Bai, Kolter and Koltun (2018)", "neuralforecast TCN, darts", "Dilated causal convolutions: a long memory without recursion", "Long windows; faster than an LSTM.", "F(t) = Σ_i k(i) x(t − d·i)", ("v", ["tcn", "gate", "att"]), n=3)
dl("dlwavenet", "WaveNet", "wavenet", "a", [], "van den Oord et al. (2016); Borovykh, Bohte and Oosterlee (2017)", "gluonts WaveNet", "Gated dilated convolutions with skip links", "Fine movements over long windows.", "z = tanh(W_f ∗ x)⊙σ(W_g ∗ x)", ("n", [2, 4, 6]), n=4)
dl("dlscinet", "SCINet", "sci", "a", [], "Liu et al. (2022)", "SCINet", "Splits the window into even and odd periods, again and again", "Movements at several speeds.", "F_even' = F_even⊙e^{φ(F_odd)} + η(F_odd')", ("n", [1, 2, 3]), d=16, n=2)
dl("dltimesnet", "TimesNet and ModernTCN", "times", "v", [V({"times": "TimesNet: folds the window by its periods", "modern": "ModernTCN: large kernels"})], "Wu et al. (2023); Luo and Wang (2024)", "neuralforecast TimesNet", "Finds the main periods and reads the window as a picture", "Several seasons at once.", "X_{2D} = reshape(X; period p_i, frequency f_i)", ("v", ["times", "modern"]), d=16, nets=1, ep=60)
dl("dltrans", "Transformer and its variants", "trans", "v", [V({"van": "Encoder and decoder", "enc": "Encoder only", "dec": "Decoder only (GPT type)", "log": "LogTrans: log-sparse with convolutions", "local": "Local attention", "ns": "Non-stationary transformer", "pyr": "Pyraformer: several scales"}), HD], "Vaswani et al. (2017); Li et al. (2019); Liu et al. (2022)", "neuralforecast VanillaTransformer, darts", "Attention: every period looks at all others", "Long series with links between distant periods. On short samples simpler networks usually win.", "Att(Q,K,V) = softmax(QKᵀ/√d)V", ("v", ["van", "enc", "dec", "ns"]), n=2, lr=.001)
dl("dlinformer", "Informer", "trans", "inf", [HD], "Zhou et al. (2021)", "neuralforecast Informer", "Only the most informative queries attend; layers shrink the window", "Long windows and horizons.", "M(q,K) = max_j(qk_jᵀ/√d) − mean_j(qk_jᵀ/√d)", ("heads", [2, 4, 8]), n=2, lr=.001)
dl("dlautoformer", "Transformers with decomposition", "auto", "v", [V({"auto": "Autoformer: attention by lags", "fed": "FEDformer: attention by frequencies", "etsf": "ETSformer: level, growth, season"}), HD], "Wu et al. (2021); Zhou et al. (2022); Woo et al. (2022)", "neuralforecast Autoformer, FEDformer", "Trend and season are split inside the network", "Clear seasons and long horizons.", "R(τ) = Σ_t x_t x_{t−τ}", ("v", ["auto", "fed", "etsf"]), lr=.001)
dl("dlpatch", "PatchTST", "patch", "v", [V({"ci": "Inputs apart", "mix": "Inputs mixed", "sea": "One season per piece"}), I("pl", "Length of a piece", 0, 0, 64, "0: a quarter of the window"), HD], "Nie et al. (2023)", "neuralforecast PatchTST, tsai", "Pieces of the window are the words of a transformer", "Long windows. One of the strongest transformers for forecasting.", "x_p ∈ R^{P×N},  z = W_p x_p + W_pos", ("v", ["ci", "mix", "sea"]), n=2, lr=.001, p=.2)
dl("dlitrans", "Transformers across series", "itr", "v", [V({"itr": "iTransformer: each series is a word", "cross": "Crossformer: time, then series", "exo": "TimeXer: predictors through a global word"}), HD], "Liu et al. (2024); Zhang and Yan (2023); Wang et al. (2024)", "neuralforecast iTransformer, TimeXer", "Attention between the target and its predictors", "Several predictors that lead the target.", "h_n = Embed(X_{:,n}),  H ← Att(H)", ("v", ["itr", "cross", "exo"]), n=2, lr=.001)
dl("dltft", "Temporal fusion transformer", "tft", "a", [HD], "Lim et al. (2021)", "neuralforecast TFT, pytorch-forecasting, darts", "Chooses its inputs, gates what is not needed, and shows its attention", "Known future predictors, and a wish to see what matters.", "GRN(a,c) = LayerNorm(a + GLU(η))", ("d", [16, 32]), d=16, nets=1, ep=80)
dl("dllinear", "Linear networks", "lin", "v", [V({"dlin": "DLinear: trend and rest", "nlin": "NLinear: distance from the last value", "rlin": "RLinear: standardised window", "lin": "Linear", "sparse": "SparseTSF: one map for all phases", "cycle": "CycleNet: learned cycle plus linear"})], "Zeng et al. (2023); Li et al. (2023); Lin et al. (2024)", "neuralforecast DLinear, NLinear", "One layer without any nonlinearity", "A must as a benchmark: it beats many transformers.", "ŷ = W_s x_s + W_t x_t", ("v", ["dlin", "nlin", "rlin", "sparse", "cycle"]), nets=3, lr=.005)
dl("dlfreq", "Networks in the frequency domain", "freq", "v", [V({"fits": "FITS: complex interpolation of the spectrum", "frets": "FreTS: perceptrons on frequencies", "film": "FiLM type: Legendre memory", "filter": "FilterNet type: learned filter"})], "Xu, Zeng and Xu (2024); Yi et al. (2023, 2024); Zhou et al. (2022)", "Codes of the authors", "Learns on the spectrum of the window", "Regular cycles; very few weights.", "ŷ = F⁻¹(W·F(x))", ("v", ["fits", "frets", "film", "filter"]))
dl("dlmamba", "State space networks", "ssm", "v", [V({"s4d": "S4D: diagonal state space", "mamba": "Mamba: selective state space", "bi": "Mamba in both directions", "sm": "S-Mamba: across series"})], "Gu, Goel and Ré (2022); Gu et al. (2022); Gu and Dao (2023); Wang et al. (2025)", "mamba-ssm, S4", "A linear system with learned, input-dependent dynamics", "Very long windows at low cost.", "h_t = Āh_{t−1} + B̄x_t,  y_t = Ch_t", ("v", ["s4d", "mamba", "sm"]), d=24, nets=1, ep=60)
dl("dlode", "Networks in continuous time", "ode", "v", [V({"node": "Neural differential equation", "ltc": "Liquid time constants (LTC)", "cfc": "Closed-form liquid network (CfC)", "koop": "Koopman operator"})], "Chen et al. (2018); Rubanova, Chen and Duvenaud (2019); Hasani et al. (2021, 2022); Liu et al. (2023)", "torchdiffeq, ncps", "The state moves by a differential equation or a linear operator", "Smooth dynamics, systems, cycles.", "dh/dt = f_θ(h, t)", ("v", ["node", "ltc", "cfc", "koop"]), n=1, nets=1)
dl("dlgen", "Generative networks", "gen", "v", [V({"diff": "Diffusion", "fm": "Flow matching", "flow": "Normalising flow", "vae": "Variational autoencoder", "gan": "Adversarial network (GAN)"})], "Kingma and Welling (2014); Goodfellow et al. (2014); Dinh, Sohl-Dickstein and Bengio (2017); Ho, Jain and Abbeel (2020); Rasul et al. (2021); Lipman et al. (2023)", "gluonts, TimeGrad, tsdiff", "Learns to draw whole future paths", "Risk questions about paths: the lowest point, the sum, the first passage.", "y = m(x) + G(ε, x)", ("v", ["diff", "flow", "vae"]), n=2, nets=1, p=.05)


def _etsfix():
    from .fc import METHODS
    f = METHODS["dlautoformer"].fn

    def g(y, H, d, o):
        return dlrun("ets", y, H, d, o, "a") if o["v"] == "etsf" else f(y, H, d, o)
    METHODS["dlautoformer"].fn = g


_etsfix()


@method("dlbayes", "Bayesian deep learning", "dl", [S("how", "How the weights become random", {"mc": "Dropout kept on (MC dropout)", "ens": "Deep ensemble", "swag": "Averaged weights (SWAG)", "lap": "Bayesian last layer", "vi": "Variational weights (Bayes by backprop)"}), S("base", "Network", {"mlp": "Perceptron", "lstm": "LSTM", "tcn": "TCN", "patch": "PatchTST"})] + [q for q in common(n=2, nets=5) if q.n not in ("loss", "tune", "trials")] + [I("draws", "Draws", 1000, 100, 20000, quick=400, step=100)], "Gal and Ghahramani (2016); Lakshminarayanan, Pritzel and Blundell (2017); Maddox et al. (2019); Blundell et al. (2015); Snoek et al. (2015)", "torch-uncertainty, blitz, laplace-torch", "Uncertainty about the weights and about the future, apart", "When the sample is short and the network should admit what it does not know.", STEPS[:3] + ["Draw weights, forecast with each draw, add the noise.", "Split the variance into weights and noise."], "Var(y) = Var_θ E[y|θ] + E_θ Var[y|θ]", dict(season=1, nonlin=1, vol=1), 1, 40, 2, ("how", ["mc", "ens", "lap"]))
def f_bay(y, H, d, o):
    return bayes(y, H, d, o)
