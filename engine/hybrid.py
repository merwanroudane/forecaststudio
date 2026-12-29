"""Hybrid models: an econometric model and a learner in one forecast; decompose, forecast and add; volatility models with networks; ES-RNN.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
from scipy import stats
from . import decomp as dc, dl, fc, mlf, pretest as pt
from .base import ModelError
from .fc import METHODS, TAUS, B, Data, F, Fc, I, S, method
from .more import RET, level, returns

# learners: key of the method, options, name, kind
LRN = {"ridge": ("ridge", {}, "Ridge regression"), "svr": ("svr", {}, "Support vector regression"), "rf": ("rf", {"trees": 200}, "Random forest"), "extra": ("extra", {"trees": 200}, "Extremely randomised trees"), "gbm": ("gbm", {}, "Gradient boosting"), "xgb": ("xgb", {}, "XGBoost"), "lgbm": ("lgbm", {}, "LightGBM"), "cat": ("cat", {"trees": 120}, "CatBoost"),
       "elm": ("elm", {}, "Extreme learning machine"), "esn": ("esn", {}, "Echo state network"), "knn": ("knn", {}, "Nearest neighbours"), "gpr": ("gpr", {"n": 250}, "Gaussian process"), "mars": ("mars", {}, "MARS"), "nnar": ("nnar", {}, "Neural autoregression"),
       "mlp": ("dlmlp", {}, "Multilayer perceptron"), "rnn": ("dlrnn", {}, "Recurrent network"), "lstm": ("dllstm", {}, "LSTM"), "bilstm": ("dllstm", {"v": "bi"}, "Bidirectional LSTM"), "attlstm": ("dllstm", {"v": "att"}, "LSTM with attention"), "cnnlstm": ("dllstm", {"v": "cnn"}, "CNN-LSTM"), "cnnbi": ("dllstm", {"v": "cnnbi"}, "CNN-BiLSTM with attention"), "gru": ("dlgru", {}, "GRU"), "bigru": ("dlgru", {"v": "bi"}, "Bidirectional GRU"),
       "cnn": ("dlcnn", {}, "Convolutional network"), "tcn": ("dltcn", {}, "Temporal convolutional network"), "trans": ("dltrans", {"v": "enc"}, "Transformer"), "patch": ("dlpatch", {}, "PatchTST"), "nbeats": ("dlnbeats", {"v": "gen"}, "N-BEATS"), "nhits": ("dlnhits", {}, "N-HiTS"), "kan": ("dlkan", {}, "Kolmogorov-Arnold network"), "xlstm": ("dlxlstm", {}, "xLSTM"), "dlinear": ("dllinear", {}, "DLinear"),
       "anfis": ("fzanfis", {}, "ANFIS (neuro-fuzzy)"), "it2": ("fzit2", {}, "Interval type-2 neuro-fuzzy"), "tsk": ("fzts", {}, "Takagi and Sugeno rules"), "frf": ("fzfrf", {}, "Fuzzy regression functions"), "nfn": ("fznfn", {}, "Neo-fuzzy neuron"), "fcm": ("fzfcm", {}, "Fuzzy cognitive map"),
       "ftchen": ("ftchen", {}, "Fuzzy time series, Chen"), "ftyu": ("ftyu", {}, "Fuzzy time series, Yu"), "fthigh": ("fthigh", {}, "Fuzzy time series, high order"), "ftpw": ("ftpw", {}, "Fuzzy time series, probabilistic")}
ECO = {"autoarima": "Automatic ARIMA", "ets": "ETS", "hw": "Holt-Winters", "holt": "Holt, damped", "theta": "Theta", "tbats": "TBATS", "ucm": "Structural model (Kalman filter)", "prophet": "Prophet", "tslm": "Trend and season regression", "ar": "Autoregression", "arfima": "ARFIMA", "arimax": "Regression with ARIMA errors", "adl": "ADL", "ecm": "Error correction", "setar": "SETAR", "msar": "Markov switching", "gas": "Score-driven model", "garch": "ARMA-GARCH", "bsts": "Bayesian structural model",
       "var": "VAR", "vecm": "VECM", "bvar": "Bayesian VAR", "favar": "Factor model", "tvar": "Threshold VAR", "har": "HAR"}
FORM = {"add": "Additive: the learner explains the errors", "mult": "Multiplicative: the learner explains the ratio", "gen": "Generalised: the learner sees the model's forecast, its errors and the lags", "inf": "Informed: the learner sees the model's forecast", "rev": "Learner first, then the model on its errors", "avg": "Weighted mean of both"}
XIN = {"no": "Only the past of what is learned", "x": "Also the past of the predictors", "pc": "Also the principal components of the predictors"}
MODEL_OPTS = {"arimax": {}, "ucm": {}, "bsts": {"sim": 500}}


def comp_opts(k, extra=None):
    m = METHODS[k]
    return {q.n: q.value("quick" if q.n in ("sim", "draws") else "mid") for q in m.opts} | {a: b for a, b in (extra or {}).items() if any(q.n == a for q in m.opts)}


def lopts(L, o):
    k, v, _ = LRN[L]
    n = {"L": o.get("win", 0), "lags": o.get("win", 0), "nets": o.get("nets", 1), "epochs": o.get("epochs", 80), "strat": o.get("strat", "rec"), "tune": o.get("tune", "no"), "trials": o.get("trials", 15)}
    return comp_opts(k, n) | v


def learn(L, y, H, d, o, mode="auto", X=None, Xf=None, xn=(), past=False, st=None, show=False):
    k = LRN[L][0]
    if X is not None and Xf is None:                                           # not known ahead, and with past=True not used
        Xf = np.repeat(X[-1:], H, 0)
    q = Data(d.s, X, Xf, xn, None, None, d.seed, d.cb, st, show, d.freq)
    q.past = past
    p = lopts(L, o)
    if any(z.n == "mode" for z in METHODS[k].opts):
        p["mode"] = mode
    if len(y) < METHODS[k].minn:
        raise ModelError(f"{LRN[L][2]} needs at least {METHODS[k].minn} periods after the first model.")
    return METHODS[k].fn(np.asarray(y, float), H, q, p)


def xinputs(d, how, n0):
    """Past predictors for the learner; only their own past is used."""
    if how == "no" or d.X is None or not d.X.shape[1]:
        return None, None, ()
    X, N = d.X[n0:], list(d.xn)
    if how == "pc" and X.shape[1] > 2:
        Z = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1)
        k = min(3, X.shape[1])
        X, N = Z @ np.linalg.svd(Z, full_matrices=False)[2][:k].T, [f"Component {j + 1}" for j in range(k)]
    return X, None, N


def crossfit(L, y, d, o, k=5):
    """Errors of the learner for periods it did not learn from."""
    key = LRN[L][0]
    if key not in mlf.LEARN:
        r = learn(L, y, 1, d, o)
        return y - r.fit, None
    p = lopts(L, o)
    f = mlf.Feats(y, d, 1, p["lags"], "auto", p["roll"], p["cal"], 0, False)
    Q, v, t, b = f.train(1)
    e = np.full(len(y), np.nan)
    j = np.arange(len(v)) * k // len(v)
    for q in range(k):
        m, c = mlf._fit(key, p, f, 1, d.seed, np.flatnonzero(j != q))
        i = j == q
        bb = b[i] if np.ndim(b) else b
        e[t[i]] = f.up(v[i], bb) - f.up(mlf._pre(m, c, Q[i]), bb)
    return e, f


def joined(y, H, d, o):
    """Two models, one after the other."""
    A, L, form = o["eco"], o["learner"], o["form"]
    y = np.asarray(y, float)
    st = d.state if isinstance(d.state, dict) else {}
    m = METHODS[A]
    if len(y) < max(m.minn, 30):
        raise ModelError(f"{ECO[A]} with a learner needs at least {max(m.minn, 30)} periods.")
    if m.pos and (y <= 0).any():
        raise ModelError(f"{ECO[A]} needs positive values.")
    if (m.x == 2 or "sys" in m.tags) and (d.X is None or not d.X.shape[1]):
        raise ModelError(f"{ECO[A]} needs at least one other series. Choose it at the top of the page.")
    use = m.x > 0
    dA = Data(d.s, d.X if use else None, d.Xf if use else None, d.xn if use else [], d.t, d.tf, d.seed, None, None, False, d.freq)
    seas = "auto" if d.s > 1 and not m.can["season"] and m.fam != "vol" else "none"

    def first(z, h):
        r = fc.once(m, z, h, dA, comp_opts(A), "none", seas)
        if r.fit is None or np.isfinite(r.fit).sum() < 25:
            raise ModelError(f"{ECO[A]} leaves too few fitted values for a learner.")
        return r
    q0 = None
    if form == "rev":
        d0 = Data(d.s, None, None, [], None, None, d.seed, None, None, False, d.freq)
        r2 = learn(L, y, H, d0, o, st=st.get("l"))
        e, _ = crossfit(L, y, d0, o)
        i = np.flatnonzero(np.isfinite(e))[0]
        r1 = fc.once(METHODS["autoarima" if A not in ("ar", "garch") else A], e[i:], H, Data(d.s, seed=d.seed), comp_opts("autoarima" if A not in ("ar", "garch") else A), "none", "none")
        f1, f2, mean = r1.mean, r2.mean, r1.mean + r2.mean
        fit = r2.fit + np.r_[np.full(i, np.nan), r1.fit]
        res, lin, non = e, np.r_[np.full(i, np.nan), r1.fit], r2.fit
        w = None
    else:
        r1 = first(y, H)
        a = np.flatnonzero(np.isfinite(r1.fit))
        a = a[0] if len(a) == a[-1] - a[0] + 1 else np.flatnonzero(~np.isfinite(r1.fit[:a[-1] + 1]))[-1] + 1
        a = max(a, 1 if form in ("gen", "inf") else 0)
        X, Xf, xn = xinputs(d, o["xin"], a)
        fA, w = r1.fit[a:], None
        res = y[a:] - fA
        if form == "mult":
            if (y <= 0).any() or (fA <= 0).any() or (r1.mean <= 0).any():
                raise ModelError("The multiplicative form needs positive values and forecasts. Choose the additive form.")
            r2 = learn(L, y[a:] / fA - 1, H, d, o, "lev", X, Xf, xn, True, st.get("l"))
            f2 = r1.mean * r2.mean
            mean, non = r1.mean + f2, fA * r2.fit
        elif form == "add":
            r2 = learn(L, res, H, d, o, "lev", X, Xf, xn, True, st.get("l"))
            f2, mean, non = r2.mean, r1.mean + r2.mean, r2.fit
        elif form in ("gen", "inf"):
            g = (fA - y[a - 1:-1])[:, None]                                    # expected change; known in advance
            gf = (r1.mean - np.r_[y[-1], r1.mean[:-1]])[:, None]
            C, N = [g], ["Change expected by the model"]
            Cf = [gf]
            if form == "gen":                                                  # last error of the model; zero is expected ahead
                C.append(np.r_[0, res[:-1]][:, None])
                Cf.append(np.r_[res[-1], np.zeros(H - 1)][:, None])
                N.append("Last error of the model")
            if X is not None:
                C.append(np.vstack([X[:1], X[:-1]]))
                Cf.append(np.repeat(X[-1:], H, 0))
                N += [f"{v}, one period before" for v in xn]
            r2 = learn(L, y[a:], H, d, o, "auto", np.hstack(C), np.hstack(Cf), N, False, st.get("l"))
            mean = r2.mean
            f2, non = mean - r1.mean, r2.fit - fA
        else:
            r2 = learn(L, y[a:], H, d, o, "auto", X, Xf, xn, True, st.get("l"))
            k = max(12, len(res) // 3)
            e1, _ = res[-k:], None
            c, _ = crossfit(L, y[a:], Data(d.s, None, None, [], None, None, d.seed), o)
            e2 = c[-k:]
            s1, s2, c12 = np.nanmean(e1 ** 2), np.nanmean(e2 ** 2), np.nanmean(e1 * e2)
            w = float(np.clip((s1 - c12) / max(s1 + s2 - 2 * c12, 1e-300), 0, 1))
            mean = (1 - w) * r1.mean + w * r2.mean
            f2, non = mean - r1.mean, w * (r2.fit - fA)
        f1, lin = r1.mean, fA
        fit = np.r_[np.full(a, np.nan), lin + non]
        res = np.r_[np.full(a, np.nan), res]
        lin, non = np.r_[np.full(a, np.nan), lin], np.r_[np.full(a, np.nan), non]
    lo, hi = y.min() - 3 * np.ptp(y), y.max() + 3 * np.ptp(y)
    mean = np.clip(mean, lo, hi)
    P = []
    if d.show:
        z = res[np.isfinite(res)]
        i = np.isfinite(fit)
        R = lambda v: float(np.sqrt(np.nanmean((y[i] - v[i]) ** 2)))
        first_ = LRN[L][2] if form == "rev" else ECO[A]
        P.append(("table", pd.DataFrame([["First model", first_ + (f", {r1.label}" if form != "rev" and r1.label else "")], ["Second model", (r1.label or ECO[A]) if form == "rev" else f"{LRN[L][2]}, {r2.label}"], ["How they are joined", FORM[form]], ["Std. deviation of the errors, first model", f"{np.nanstd(res):.4g}"], ["Std. deviation of the errors, both", f"{np.nanstd(y[i] - fit[i]):.4g}"]] + ([["Weight of the learner", f"{w:.2f}"]] if w is not None else []), columns=["Item", "Value"]), "The two models", "The second figure is measured on data that the learner has seen; only the test period can tell whether it helps."))
        if len(z) > 40:
            c = pt.check(z, d.s)
            P.append(("table", pd.DataFrame([{"Question": q["Question"], "Test": q.get("Test", ""), "p-value": q.get("p", np.nan), "Found": "yes" if q["found"] else "no"} for q in c["Q"]]), "Is anything left in the errors of the first model?", "The second model has work to do only if memory, nonlinearity or changing variance is left."))
        P.append(("comp", {"First model": lin if form != "rev" else non, "Added by the second model": non if form != "rev" else lin}, "What each model contributes"))
        if H > 1:
            a_, b_ = (f1, f2) if form != "rev" else (f2, f1)
            P.append(("fan", {"First model alone": a_, "Both together": mean}, "Forecast without and with the second model", ""))
            P.append(("curves", np.arange(1, H + 1), {"Added by the second model": b_}, "Correction by horizon", "Horizon", "Amount"))
    return Fc(mean, fit=fit, k=(r1.k or 2) + 3, label=f"{LRN[L][2]} and {ECO[A]}" if form == "rev" else f"{ECO[A]} and {LRN[L][2]}", parts=P, state=dict(l=r2.state))


def parts_of(o):
    """The models of a hybrid, for the comparison in the test period."""
    if "eco" in o:
        k, v, n = LRN[o["learner"]]
        return [(o["eco"], comp_opts(o["eco"]), ECO[o["eco"]]), (k, lopts(o["learner"], o), n)]
    if "slow" in o:
        k, v, n = LRN[o["fast"]]
        return [("autoarima", comp_opts("autoarima"), "Automatic ARIMA, without the decomposition"), (k, lopts(o["fast"], o), n + ", without the decomposition")]
    if "vols" in o:
        return [("garch", comp_opts("garch", {"ret": o["ret"]}), "GARCH alone"), ("ewma", comp_opts("ewma", {"ret": o["ret"]}), "EWMA alone")]
    return [("hw", comp_opts("hw"), "Holt-Winters"), ("dllstm", comp_opts("dllstm", {"nets": 1}), "LSTM")]


FAST = ["lgbm", "xgb", "rf", "gbm", "cat", "extra", "svr", "gpr", "knn", "elm", "esn", "mars", "nnar", "ridge"]
DEEP = ["lstm", "bilstm", "attlstm", "cnnlstm", "cnnbi", "gru", "bigru", "rnn", "mlp", "cnn", "tcn", "trans", "patch", "nbeats", "nhits", "kan", "xlstm", "dlinear"]
FUZZ = ["anfis", "it2", "tsk", "frf", "nfn", "fcm", "ftchen", "ftyu", "fthigh", "ftpw"]
LN = lambda first: S("learner", "Learner", {k: LRN[k][2] for k in [first] + [q for q in (FUZZ + DEEP + FAST if first in FUZZ else DEEP + FAST + FUZZ) if q != first]})
MORE = [I("win", "Window or lags of the learner", 0, 0, 200, "0: automatic"), S("strat", "Several periods ahead (trees, regressions)", mlf.STRAT), I("nets", "Networks to average (deep learners)", 1, 1, 10, deep=5), I("epochs", "Largest number of epochs (deep learners)", 80, 10, 1000, quick=30, deep=250, step=10), S("tune", "Search of the learner's settings", mlf.SEARCH, "no"), I("trials", "Settings tried", 15, 4, 200, quick=8, deep=40)]
JS = ["Estimate the econometric model.", "Test its errors: memory, nonlinearity, changing variance.", "Let the learner explain what is left, or give it the forecast of the model as an input.", "Join both forecasts.", "Compare the hybrid with each of its parts on the same past dates."]


def hy(key, name, ecos, learner, form, ref, pk, desc, when, x=1, eq="ŷ = L̂_t + N̂(e_{t−1}, …)", minn=40, forms=None, xin="no", tags="", sens=None):
    E = S("eco", "Econometric model", {k: ECO[k] for k in ecos})
    fs = forms or list(FORM)
    fs = [form] + [f for f in fs if f != form]
    O = [E, LN(learner), S("form", "How they are joined", {f: FORM[f] for f in fs})] + ([S("xin", "The learner also sees", {k: XIN[k] for k in [xin] + [q for q in XIN if q != xin]})] if x else []) + MORE

    @method(key, name, "hyb", O, ref, pk, desc, when, JS, eq, dict(season=1, nonlin=1, trend=1), x, minn, 2, sens or ("form", fs[:4]), False, tags)
    def fn(y, H, d, o):
        return joined(y, H, d, {"xin": "no"} | o)
    return fn


ZH = "Zhang (2003); Khashei and Bijari (2011)"
hy("hybrid", "Build your own hybrid", ["autoarima", "ets", "theta", "hw", "holt", "tbats", "ucm", "prophet", "tslm", "ar", "arfima", "arimax", "adl", "ecm", "setar", "msar", "gas", "garch", "bsts"], "lstm", "add", ZH + "; Hajirahimi and Khashei (2019)", "forecastHybrid, nnfor", "Any econometric model with any learner, joined in six ways", "To compare combinations on your own series: 19 models, 32 learners, 6 forms.")
hy("hyarima", "ARIMA with a learner", ["autoarima", "arfima", "arimax", "ar"], "lstm", "add", ZH + "; Pai and Lin (2005)", "forecastHybrid", "ARIMA for the linear part, a network or trees for the rest", "The most used hybrid: linear memory plus nonlinear leftovers.")
hy("hyets", "Exponential smoothing with a learner", ["ets", "hw", "holt", "theta", "tbats"], "lstm", "add", "Smyl (2020); Panigrahi and Behera (2017)", "forecastHybrid", "Level, trend and season by smoothing, the rest by a learner", "Series with a clear season. The joint estimation of both parts is on the page ES-RNN.")
hy("hyprophet", "Prophet with a learner", ["prophet"], "lstm", "add", "Taylor and Letham (2018); Triebe et al. (2021)", "NeuralProphet", "Prophet for trend, season and events; a network for the short-run memory that Prophet ignores", "Daily or monthly business series. NeuralProphet follows the same idea.")
hy("hyucm", "Structural model with a learner", ["ucm", "bsts", "gas"], "lstm", "add", "Harvey (1989); Rangapuram et al. (2018)", "–", "Kalman filter for the components, a learner for the rest", "When the components should still be read, but the irregular part has nonlinear memory.")
hy("hyecm", "Error correction or ADL with a learner", ["ecm", "adl"], "lgbm", "gen", "Engle and Granger (1987); Coulombe (2022)", "–", "The long-run relation as an input or first step of a learner", "Series that share a long-run relation with their predictors.", x=2, xin="x", minn=50)
hy("hyvar", "VAR with a learner", ["var", "bvar", "tvar"], "lstm", "add", "Wutsqa, Subanar and Sujuti (2006); Aydin and Cavdar (2015)", "–", "A vector autoregression for the linear links between the series, a learner for the rest", "Several series that move each other, with nonlinear leftovers.", x=2, xin="x", minn=50, tags="sys", eq="ŷ_t = VAR(Y_{t−1}, …) + N(e_{t−1}, X_{t−1}, …)")
hy("hyvecm", "VECM with a learner", ["vecm"], "gru", "inf", "Johansen (1995); Zhang (2003)", "–", "The forecast of the VECM becomes an input of the learner, or the learner explains its errors", "Cointegrated series.", x=2, xin="x", minn=50, tags="sys")
hy("hyfactor", "Factor model with a learner", ["favar"], "lgbm", "inf", "Stock and Watson (2002); Babii, Ghysels and Striaukas (2022)", "–", "Factors gather many predictors; a learner uses the factors and the model's forecast", "Many predictors, short sample.", x=2, xin="pc", minn=50, tags="sys")
hy("hyhar", "HAR with a learner", ["har"], "lstm", "add", "Corsi (2009); Christensen, Siggaard and Veliyev (2023)", "–", "The HAR model for the long memory of volatility, a learner for the rest", "Realised variance or another measure of volatility.", minn=80)


# ==================================================================== decompose, forecast, add
KD = {k: v for k, v in dc.KINDS.items() if k not in ("ham",)} | {"two": "CEEMDAN, then VMD of the fastest mode"}
SLOW = {"autoarima": "Automatic ARIMA", "theta": "Theta", "ets": "ETS", "holt": "Holt, damped", "same": "The learner as well"}


def haar(y, J):
    """Wavelet parts that use only the past (à trous, Haar): details by scale and the smooth part."""
    c, D = np.asarray(y, float), {}
    for j in range(J):
        k = 2 ** j
        n = .5 * (c + np.r_[np.full(k, c[0]), c[:-k]])
        D[f"Detail {2 * k} to {4 * k} periods"] = c - n
        c = n
    D["Smooth"] = c
    return D


def split(y, kind, s, K, seed):
    if kind != "two":
        C = dc.run(y, kind, s, K, seed, 30)
    else:
        C = dc.run(y, "ceemdan", s, K, seed, 30)
        k = next(iter(C))
        V = dc.run(C[k], "vmd", s, 3, seed)
        C = {f"{k}, {a}": v for a, v in V.items()} | {a: v for a, v in C.items() if a != k}
    R = {}
    for k, v in C.items():
        v = np.asarray(v, float)
        if not np.isfinite(v).all():
            v = pd.Series(v).interpolate(limit_direction="both").to_numpy()
        if np.std(v) > 1e-9 * np.std(y) or not R:
            R[k] = v
    d = y - sum(R.values())
    k = list(R)[-1]
    if np.abs(d).max() > 1e-9 * max(np.std(y), 1e-12):
        R[k] = R[k] + d
    return R


def group(C, y, g):
    """Joins components of similar disorder (permutation entropy)."""
    if g == 0 or len(C) <= g:
        return C
    e = np.array([dc.perm(v) for v in C.values()])
    o = np.argsort(-e)
    N, R = list(C), {}
    for j, q in enumerate(np.array_split(o, g)):
        R[("Fast" if j == 0 else "Slow" if j == g - 1 else f"Middle{'' if g == 3 else f' {j}'}") + f" ({len(q)})"] = sum(C[N[i]] for i in q)
    return R


def parted(y, H, d, o):
    y, L, sl = np.asarray(y, float), o["fast"], o["slow"]
    n = len(y)
    st = d.state if isinstance(d.state, dict) else {}
    if o["how"] == "inp":                                                      # parts as inputs of one learner
        C = haar(y, o["K"]) if o["kind"] in ("modwt", "haar") else None
        if C is None:
            raise ModelError("Parts as inputs of one learner need wavelets that use only the past. Choose the Haar wavelets.")
        X = np.column_stack(list(C.values())[:-1])
        r = learn(L, y, H, d, o, "auto", X, None, list(C)[:-1], True, st.get("l"), d.show)
        P = [("comp", C, "The parts that the learner sees")] + (r.parts or [])
        return Fc(r.mean, fit=r.fit, k=r.k, label=f"{LRN[L][2]} on {len(C) - 1} wavelet parts", parts=P if d.show else [], state=dict(l=r.state))
    C = group(haar(y, o["K"]) if o["kind"] == "haar" else split(y, o["kind"], d.s, o["K"], d.seed), y, o["g"])
    F_, G, rows, S1 = {}, {}, [], {}
    q = Data(d.s, None, None, [], None, None, d.seed, None, None, False, d.freq)
    var = np.var(y) or 1.
    for j, (k, v) in enumerate(C.items()):
        per = 2 * n / max((np.diff(np.sign(v - v.mean())) != 0).sum() + 1, 1)
        e = dc.perm(v)
        slow = sl != "same" and (per > max(2 * d.s, 24) or e < .45)
        try:
            if np.std(v) < 1e-3 * np.std(y):
                f, ft, nm = np.full(H, v[-1]), v, "Last value"
            elif slow:
                r = fc.once(METHODS[sl], v, H, q, comp_opts(sl), "none", "none")
                f, ft, nm = r.mean, r.fit, SLOW[sl]
            else:
                r = learn(L, v, H, q, o, "lev" if per < 24 else "auto", st=st.get("l", {}).get(j))
                f, ft, nm, S1[j] = r.mean, r.fit, LRN[L][2], r.state
        except (ModelError, np.linalg.LinAlgError, ValueError):
            r = fc.once(METHODS["ar"], v, H, q, comp_opts("ar"), "none", "none")
            f, ft, nm = r.mean, r.fit, "Autoregression"
        f = np.clip(f, v.min() - np.ptp(v), v.max() + np.ptp(v))
        F_[k], G[k] = f, ft if ft is not None else v
        rows.append({"Part": k, "Model": nm, "Mean period length": per, "Disorder (permutation entropy)": e, "Variance, % of the series": 100 * np.var(v) / var})
        d.cb((j + 1) / len(C))
    mean, fit = sum(F_.values()), sum(G.values())
    P = []
    if d.show:
        P = [("comp", {b_: v for b_, v in C.items()}, "The parts of the series"), ("table", pd.DataFrame(rows), "Parts and their models", "At every past date of the test the series is decomposed again with the data known then."),
             ("comp", {f"{k}, error of its model": v - G[k] for k, v in C.items()}, "Errors by part")]
        if H > 1:
            P.append(("curves", np.arange(1, H + 1), F_, "Forecast of each part", "Horizon", ""))
    return Fc(mean, fit=fit, k=5, label=f"{KD.get(o['kind'], 'Haar wavelets')}, {len(C)} parts", parts=P, state=dict(l=S1))


def deco(key, name, kinds, ref, pk, desc, when, fast="lstm", K=4, how=False, g=3):
    D = {k: KD.get(k, "Haar wavelets that use only the past (à trous)") for k in kinds}
    O = [S("kind", "Decomposition", D), I("K", "Parts", K, 2, 10), I("g", "Join parts of similar disorder into", g, 0, 6, "0: every part has a model of its own")] + ([S("how", "Use of the parts", {"each": "One model for each part, then the sum", "inp": "Parts as inputs of one learner (Haar wavelets)"})] if how else []) + [S("fast", "Learner for the fast parts", {k: LRN[k][2] for k in [fast] + [q for q in DEEP + FAST if q != fast]}), S("slow", "Model for the slow parts", SLOW)] + MORE

    @method(key, name, "hyb", O, ref, pk, desc, when, ["Decompose the series with the data known at the date.", "Measure the disorder of each part; join parts that are alike.", "Fast parts go to the learner, slow parts to a simple model.", "Add the forecasts.", "Compare with the same models without a decomposition."], "ŷ = Σ_k f_k(c_k),  y = Σ_k c_k", dict(season=1, nonlin=1, trend=1), 0, 48, 2, ("K", [3, 5, 7]))
    def fn(y, H, d, o):
        return parted(y, H, d, {"how": "each"} | o)
    return fn


deco("hydecomp", "Decompose, forecast, add", ["stl", "ssa", "vmd", "ceemdan", "eemd", "emd", "ewt", "modwt", "mstl", "classic", "hp", "two"], "Yu, Wang and Lai (2008); Qian et al. (2019); Theodosiou (2011)", "forecast::stlm, Rssa, vmdpy", "Any decomposition with any learner", "Series with movements at several speeds. Beware of studies that decompose the whole sample first: their errors look far too small.")
deco("hywave", "Wavelets with a learner", ["haar", "modwt", "ewt"], "Renaud, Starck and Murtagh (2005); Aminghafari and Poggi (2007); Paul and Garai (2021)", "R: WaveletLSTM, WaveletArima, WaveletML, WaveletANN", "Wavelet-LSTM, wavelet-ARIMA, wavelet-trees", "Shocks and cycles at several scales. The Haar version uses only the past, so nothing leaks from the future.", how=True, g=0)
deco("hyemd", "Empirical or variational modes with a learner", ["ceemdan", "eemd", "emd", "vmd", "two"], "Huang et al. (1998); Torres et al. (2011); Dragomiretskiy and Zosso (2014); Cao, Li and Li (2019)", "R: EMDANNhybrid, eemdTDNN, VMDML; Python: CEEMDAN_LSTM", "CEEMDAN-LSTM, EEMD-SVR, VMD-LSTM and their relatives", "Irregular, nonstationary series such as energy prices.", K=5)


# ==================================================================== volatility and networks
GV = {"garch": "GARCH", "egarch": "EGARCH", "gjr": "GJR-GARCH", "aparch": "APARCH", "tgarch": "TGARCH", "csgarch": "Component GARCH"}
NV = {"lstm": ("rec", "van"), "bilstm": ("rec", "bi"), "gru": ("rec", "van"), "cnnlstm": ("rec", "cnn"), "attlstm": ("rec", "att"), "tcn": ("tcn", "tcn"), "trans": ("trans", "enc"), "mlp": ("mlp", "res")}


@method("hygarch", "GARCH with a neural network", "hyb", [S("vols", "GARCH models that feed the network", {"garch": "GARCH", "gjr": "GJR-GARCH", "egarch": "EGARCH", "garch egarch": "GARCH and EGARCH", "garch egarch gjr": "GARCH, EGARCH and GJR", "garch egarch ewma": "GARCH, EGARCH and EWMA", "none": "None: the network alone"}, "garch egarch"), S("net", "Network", {k: LRN[k][2] for k in NV}), S("form", "What the network gives", {"cor": "A correction of the GARCH variance", "var": "The variance itself"}), S("dist", "Shocks", {"boot": "Drawn from the past", "t": "Student t", "norm": "Normal"}), RET, I("L", "Window, periods", 20, 5, 120), I("dn", "Units", 16, 4, 128, step=4), I("nets", "Networks to average", 2, 1, 10, quick=1, deep=5), I("epochs", "Largest number of epochs", 60, 5, 500, quick=25, deep=150, step=5), F("lr", "Learning rate", .003, 1e-4, .05, step=.001), I("sim", "Simulated futures", 2000, 500, 20000, quick=1000, step=500), S("warm", "In the test period", dl.WARM)],
        ref="Donaldson and Kamstra (1997); Kristjanpoller and Minutolo (2015); Kim and Won (2018); Liu and So (2020)", pk="harlstmgarch, garchai", desc="GARCH variances enter a network that forecasts the variance at each horizon", when="Returns of assets, exchange rates or prices, whose volatility reacts in ways that GARCH alone does not catch.", steps=["Estimate the GARCH models; take their variances.", "Windows of past squared shocks, signs and variances enter the network.", "Learn the variance of every horizon by its likelihood (QLIKE), on past windows only.", "Shocks drawn from the past give the distribution of the returns, and of the level."], eq="σ²_{t+h} = σ²_{G,t+h}·exp(N_h(e², sign e, σ²_G))", can=dict(vol=1, nonlin=1), minn=150, slow=2, sens=("vols", ["garch", "garch egarch", "none"]))
def f_hyg(y, H, d, o):
    import torch
    from . import nets as N
    from .garch import Garch
    r = returns(y, o["ret"])
    sc = r.std() or 1.
    z = r / sc
    n = len(z)
    ks = [] if o["vols"] == "none" else o["vols"].split()
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        S2, FH, mu, names = [], [], None, []
        for k in ks or ["garch"]:
            if k == "ewma":
                from .more import _ew
                e = z - z.mean()
                v = _ew(e, .94, (e[:50] ** 2).mean())
                S2.append(v), FH.append(np.full(H, .94 * v[-1] + .06 * e[-1] ** 2)), names.append("EWMA")
                continue
            m = Garch(z, k, "std", 1, 1, 1, 0).fit()
            v = np.asarray(m.h, float)
            S2.append(np.r_[np.full(n - len(v), v[0]), v])
            FH.append(m.forecast(H, 1000, d.seed)[1].mean(0)), names.append(GV[k])
            if mu is None:
                e0 = np.asarray(m.e, float)
                mu = np.r_[np.full(n - len(e0), 0.), z[-len(e0):] - e0] if len(e0) < n else z - e0
                Ym = m.forecast(H, 1000, d.seed)[0].mean(0)
        e = z - mu
        base = S2[0]                                                          # variance for period t, known at t-1
        # the same variance several periods ahead, by the persistence of the first model
        w = float(np.mean(base))
        ph = np.clip(np.corrcoef(base[1:], base[:-1])[0, 1], 0, .999)
        L = min(o["L"], n // 4)
        C = [np.log(e ** 2 + .02), np.sign(e) * np.minimum(np.abs(e), 6)] + ([np.log(np.maximum(v, 1e-6)) for v in S2] if ks else [])
        cn = ["Squared shocks (log)", "Shocks"] + ([f"Variance, {a}" for a in names] if ks else [])
        Z = np.column_stack(C)
        nx = np.r_[base[1:], FH[0][0]]                                        # variance for t+1 known at t
        if ks:                                                                # columns hold what is known at the end of each period
            for j, v in enumerate(S2):
                Z[:, 2 + j] = np.log(np.maximum(np.r_[v[1:], FH[j][0]], 1e-6))
        st = d.state if isinstance(d.state, dict) and d.state.get("vol") else None
        mx, sx = (Z.mean(0), np.where(Z.std(0) > 1e-9, Z.std(0), 1)) if not st or o["warm"] == "new" else st["scale"]
        Z = ((Z - mx) / sx).astype(np.float32)
        t = np.arange(L, n)                                                    # first period to forecast
        X = torch.from_numpy(Z[t[:, None] + np.arange(-L, 0)])
        B0 = np.array([w + ph ** h * (nx[t - 1] - w) for h in range(H)]).T if o["form"] == "cor" and ks else np.full((len(t), H), np.log(1.))
        B0 = np.log(np.maximum(B0, 1e-6)) if o["form"] == "cor" and ks else np.zeros((len(t), H))
        i = t[:, None] + np.arange(H)
        E2 = np.where(i < n, e[np.minimum(i, n - 1)] ** 2, np.nan)
        T2, T0 = torch.from_numpy(E2.astype(np.float32)), torch.from_numpy(B0.astype(np.float32))
        nv = max(10, int(.2 * len(t)))
        cut = t[-nv]
        Tr = torch.from_numpy(np.where(i < cut, E2, np.nan)[:-nv].astype(np.float32))
        net, var = NV[o["net"]]
        c = dict(L=L, act="gelu", ker=3, heads=4, cell="gru" if o["net"] == "gru" else "lstm", p=.1, n=1, d=o["dn"], win=0)
        W = type("W", (), dict(L=L, H=H, K=Z.shape[1] - 1, Kf=0, s=1))

        def loss(m, a, b, q):
            l = (b + m(a, a.new_zeros(len(a), H, 0))[..., 0].clamp(-4, 4))
            k = torch.isfinite(q)
            return ((torch.nan_to_num(q) * torch.exp(-l) + l) * k).sum() / k.sum().clamp(min=1)
        M, HI, EP = [], [], []
        for j in range(o["nets"]):
            torch.manual_seed(d.seed * 100 + j)
            m = N.NETS[net](dl.cfg(W, c | {"loss": "mse"}, net, var))
            last = m.h.l
            torch.nn.init.zeros_(last.weight), torch.nn.init.zeros_(last.bias)
            keep_ = st and o["warm"] != "new"
            if keep_:
                m.load_state_dict(st["w"][j])
            op = torch.optim.AdamW(m.parameters(), lr=o["lr"] * (.3 if keep_ else 1), weight_decay=1e-3)
            g = torch.Generator().manual_seed(j)
            hist, best, bw, bad, ne = [], np.inf, None, 0, 0
            for ep in range(0 if keep_ and o["warm"] == "keep" else 4 if keep_ else o["epochs"]):
                m.train()
                a_, q_, b_ = (X, T2, T0) if keep_ else (X[:-nv], Tr, T0[:-nv])
                tot = 0.
                for q in torch.randperm(len(a_), generator=g).split(64):
                    op.zero_grad()
                    l = loss(m, a_[q], b_[q], q_[q])
                    l.backward()
                    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.)
                    op.step()
                    tot += float(l.detach()) * len(q) / len(a_)
                if keep_:
                    continue
                m.eval()
                with torch.no_grad():
                    v = float(loss(m, X[-nv:], T0[-nv:], T2[-nv:]))
                hist.append((tot, v))
                if v < best - 1e-5:
                    best, bw, bad, ne = v, {k: p.detach().clone() for k, p in m.state_dict().items()}, 0, ep + 1
                else:
                    bad += 1
                    if bad > 10:
                        break
            if bw:
                m.load_state_dict(bw)
            m.eval()
            M.append(m), HI.append(hist), EP.append(ne)
            d.cb((j + 1) / o["nets"])
        XN = torch.from_numpy(Z[-L:][None])
        with torch.no_grad():
            lg = np.mean([m(XN, XN.new_zeros(1, H, 0))[0, :, 0].clamp(-4, 4).numpy() for m in M], 0)
            la = np.mean([m(X, X.new_zeros(len(X), H, 0))[..., 0].clamp(-4, 4).numpy() for m in M], 0)
        s2 = np.exp((np.log(np.maximum(FH[0], 1e-6)) if o["form"] == "cor" and ks else 0) + lg)
        h1 = np.exp(B0[:, 0] + la[:, 0])                                       # one step ahead, inside the sample
        u = e[t] / np.sqrt(h1)
        k = np.sqrt(np.mean(u ** 2))
        g = d.rng()
        Ns = int(o["sim"])
        if o["dist"] == "boot":
            U = g.choice((u - u.mean()) / u.std(), (Ns, H))
        elif o["dist"] == "t":
            nu = max(stats.t.fit(u, floc=0)[0], 2.5)
            U = g.standard_t(nu, (Ns, H)) * np.sqrt((nu - 2) / nu)
        else:
            U = g.standard_normal((Ns, H))
        R = (Ym + np.sqrt(s2) * k * U) * sc
        P, fit = level(y, o["ret"], R, mu * sc)
        pt_ = []
        if d.show:
            q = lambda v: float(np.nanmean(E2[-nv:, 0] / v[-nv:] + np.log(v[-nv:])))
            gv = base[t]
            pt_ = [("table", pd.DataFrame([["GARCH models", ", ".join(names) if ks else "none"], ["Network", LRN[o["net"]][2]], ["Windows", f"{len(t):,}"], ["Epochs until the best validation", ", ".join(map(str, EP))], ["QLIKE on the last fifth, " + names[0] + " alone", f"{q(gv):.4f}"], ["QLIKE on the last fifth, with the network", f"{q(h1):.4f}"]], columns=["Item", "Value"]), "The model", "QLIKE: smaller is better. The last fifth chose the number of epochs, so judge by the test period."),
                   ("lines", {"With the network": np.r_[np.full(len(y) - len(h1), np.nan), np.sqrt(h1) * k * sc], names[0] + " alone": np.r_[np.full(len(y) - len(gv), np.nan), np.sqrt(gv) * sc]}, "Volatility through time, one period ahead", ""),
                   ("fan" if H > 1 else "curves", {"With the network": np.sqrt(s2) * k * sc, names[0] + " alone": np.sqrt(FH[0]) * sc}, "Volatility in the coming periods", "") if H > 1 else ("note", f"Volatility of the next period: {np.sqrt(s2[0]) * k * sc:.4g} ({names[0]} alone: {np.sqrt(FH[0][0]) * sc:.4g}).")]
            if HI[0]:
                pt_.append(("curves", np.arange(1, len(HI[0]) + 1), {"Learning": [a for a, _ in HI[0]], "Validation": [a for _, a in HI[0]]}, "Learning curves", "Epoch", "QLIKE"))
            bs, im = None, []
            rg = np.random.default_rng(1)
            with torch.no_grad():
                bs = float(loss(M[0], X[-nv:], T0[-nv:], T2[-nv:]))
                for j in range(Z.shape[1]):
                    A = X[-nv:].clone()
                    A[..., j] = A[torch.from_numpy(rg.permutation(nv))][..., j]
                    im.append(float(loss(M[0], A, T0[-nv:], T2[-nv:])) - bs)
            pt_.append(("bar", [cn[j] for j in np.argsort(im)[::-1]], np.sort(im)[::-1], "Rise of QLIKE when an input is shuffled", ""))
            g_, sh = np.linspace(-4, 4, 41), []
            a = XN.repeat(41, 1, 1)
            v = torch.from_numpy(g_.astype(np.float32))
            a[:, -1, 1] = (v - float(mx[1])) / float(sx[1])
            a[:, -1, 0] = (torch.log(v ** 2 + .02) - float(mx[0])) / float(sx[0])
            with torch.no_grad():
                sh = np.exp(np.mean([m(a, a.new_zeros(41, H, 0))[:, 0, 0].numpy() for m in M], 0))
            pt_.append(("curves", g_, {"Factor on the variance": sh}, "News impact learned by the network, for the last window", "Shock of the last period, in std. deviations", "Factor"))
        return Fc(P.mean(0), paths=P, fit=fit, k=5, label=(" and ".join(names) + ", " if ks else "") + LRN[o["net"]][2], parts=pt_, state=dict(vol=1, w=[m.state_dict() for m in M], scale=(mx, sx)))
    finally:
        torch.set_num_threads(old)


# ==================================================================== ES-RNN
@method("esrnn", "ES-RNN: smoothing inside a network", "comp", [I("L", "Window, periods", 0, 0, 120, "0: one season, or 8"), I("dn", "Units", 24, 4, 128, step=4), S("cell", "Cell", {"lstm": "LSTM, dilated", "gru": "GRU"}), S("loss", "Loss", {"q": "Pinball at 48% (as in the competition)", "mae": "Absolute errors", "mse": "Squared errors"}), I("epochs", "Epochs", 60, 10, 500, quick=30, deep=150, step=10), F("lr", "Learning rate", .01, 1e-4, .1, step=.002), I("nets", "Networks to average", 3, 1, 10, quick=1, deep=5), I("use", "Last periods used", 360, 60, 3000, "The smoothing runs period by period, so long series take time.")], ref="Smyl (2020)", pk="ESRNN, neuralforecast", desc="Level and season by exponential smoothing, trend by a recurrent network, all estimated together", when="Winner of the M4 competition (point forecasts and intervals), there with thousands of series at once. With one series alone its advantage is smaller.", steps=["Smooth level and season with parameters that are learned.", "Take both out of every window.", "The network forecasts what follows; level and season are put back.", "One loss for smoothing and network together."], eq="ŷ_{t+h} = exp(NN(x)_h)·l_t·s_{t+h}", can=dict(season=1, nonlin=1, trend=1), minn=36, slow=2, sens=("loss", ["q", "mse"]))
def f_esrnn(y, H, d, o):
    import torch
    from .nets import Rec
    y0 = np.asarray(y, float)
    pos = (y0 > 0).all()
    y = y0[-o["use"]:]
    s = d.s if d.s > 1 and len(y) >= 3 * d.s else 1
    z = np.log(y) if pos else y / (np.std(y) or 1)
    n = len(z)
    L = min(o["L"] or max(s, 8), n // 3)
    old = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        Y = torch.tensor(z, dtype=torch.float32)
        if s > 1:
            k = n // s
            i0 = np.mean(z[:min(k, 3) * s].reshape(-1, s) - z[:min(k, 3) * s].reshape(-1, s).mean(1, keepdims=True), 0)
        out, fits, HI, sm = [], [], [], None
        for j in range(o["nets"]):
            torch.manual_seed(d.seed * 100 + j)
            a, g = torch.nn.Parameter(torch.tensor(-.5)), torch.nn.Parameter(torch.tensor(-1.))
            S0 = torch.nn.Parameter(torch.tensor(i0 if s > 1 else [0.], dtype=torch.float32))
            R = Rec(o["cell"], 1, o["dn"], 2, dil=o["cell"] == "lstm")
            h = torch.nn.Linear(o["dn"], H)
            with torch.no_grad():
                h.weight.mul_(.1), h.bias.zero_()
            op = torch.optim.Adam([{"params": [a, g, S0], "lr": o["lr"] * 1.5}, {"params": list(R.parameters()) + list(h.parameters()), "lr": o["lr"]}])
            t = np.arange(L, n)
            i = torch.from_numpy(t[:, None] + np.arange(-L, 0))
            q = t[:, None] + np.arange(H)
            ok = torch.from_numpy(q < n)
            tg = torch.from_numpy(np.minimum(q, n - 1))

            def smooth():
                al, ga = torch.sigmoid(a), torch.sigmoid(g)
                l, sv, lv = Y[0] - S0[0], list(S0.unbind(0)), []
                for u in range(n):
                    e = Y[u] - sv[u] if s > 1 else Y[u]
                    l = al * e + (1 - al) * l
                    lv.append(l)
                    if s > 1:
                        sv.append(ga * (Y[u] - l) + (1 - ga) * sv[u])
                sv = torch.stack(sv) if s > 1 else torch.zeros(n + 1)
                return torch.stack(lv), sv
            H_ = []
            for ep in range(o["epochs"]):
                op.zero_grad()
                lv, sv = smooth()
                b = lv[torch.from_numpy(t - 1)][:, None]
                x = Y[i] - b - (sv[i] if s > 1 else 0)
                f = h(R(x[..., None])[:, -1])
                # season of the horizon: last value known at the origin
                sh = sv[torch.from_numpy(t[:, None] + np.arange(H) % s)] if s > 1 else 0
                e = (Y[tg] - b - sh - f)[ok]
                l = (torch.maximum(.48 * e, -.52 * e).mean() * 2 if o["loss"] == "q" else e.abs().mean() if o["loss"] == "mae" else (e ** 2).mean()) + 2. * ((lv[2:] - 2 * lv[1:-1] + lv[:-2]) ** 2).mean()
                l.backward()
                torch.nn.utils.clip_grad_norm_(list(R.parameters()) + list(h.parameters()), 1.)
                op.step()
                H_.append(float(l.detach()))
                d.cb((j + (ep + 1) / o["epochs"]) / o["nets"])
            with torch.no_grad():
                lv, sv = smooth()
                w = Y[n - L:] - lv[-1] - (sv[n - L:n] if s > 1 else 0)
                f = h(R(w[None, :, None])[:, -1])[0]
                out.append((lv[-1] + f + (sv[n:][torch.arange(H) % s] if s > 1 else 0)).numpy())
                b = lv[torch.from_numpy(t - 1)][:, None]
                x = Y[i] - b - (sv[i] if s > 1 else 0)
                fits.append((b[:, 0] + h(R(x[..., None])[:, -1])[:, 0] + (sv[torch.from_numpy(t)] if s > 1 else 0)).numpy())
                HI.append(H_)
                sm = (lv.numpy(), sv.numpy(), float(torch.sigmoid(a)), float(torch.sigmoid(g)))
        bk = np.exp if pos else (lambda v: v * (np.std(y) or 1))
        mean = bk(np.median(out, 0) if len(out) > 2 else np.mean(out, 0))
        fit = np.full(len(y0), np.nan)
        fit[len(y0) - n + L:] = bk(np.mean(fits, 0))
        P = []
        if d.show:
            pad = lambda v: np.r_[np.full(len(y0) - len(v), np.nan), v]
            P = [("table", pd.DataFrame([["Smoothing of the level", f"{sm[2]:.3f}"]] + ([["Smoothing of the season", f"{sm[3]:.3f}"]] if s > 1 else []) + [["Season length", str(s)], ["Window", f"{L} periods"], ["Works on", "logarithms" if pos else "the series as it is"]], columns=["Item", "Value"]), "Smoothing parameters, learned with the network"),
                 ("comp", {"Level": pad(bk(sm[0]))} | ({"Season": pad(np.exp(sm[1][:n]) if pos else bk(sm[1][:n]))} if s > 1 else {}), "Level and season"),
                 ("curves", np.arange(1, len(HI[0]) + 1), {f"Network {j + 1}": h_ for j, h_ in enumerate(HI[:5])}, "Learning curves", "Epoch", "Loss")]
            if len(out) > 1 and H > 1:
                P.append(("fan", {f"Network {j + 1}": bk(v) for j, v in enumerate(out)}, "Forecasts of the single networks", ""))
        return Fc(mean, fit=fit, k=6, label=f"window of {L} periods, {o['nets']} networks", parts=P)
    finally:
        torch.set_num_threads(old)
