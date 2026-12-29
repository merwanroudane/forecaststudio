"""Foundation models: trained before on many series, used here without training. Each model runs in its own process, which returns its memory when it closes.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import hashlib
import os
import pickle
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd
from .base import ModelError
from .fc import TAUS, B, Fc, I, S, method

# id, kind, size on disk in MB, memory of the process at its peak in MB (measured or estimated from the size), predictors, year, licence
MODELS = {
    "bolt-tiny": ("amazon/chronos-bolt-tiny", "bolt", 35, 560, False, "Chronos-Bolt tiny", "Apache 2.0"),
    "bolt-small": ("amazon/chronos-bolt-small", "bolt", 191, 725, False, "Chronos-Bolt small", "Apache 2.0"),
    "bolt-base": ("amazon/chronos-bolt-base", "bolt", 821, 1400, False, "Chronos-Bolt base", "Apache 2.0"),
    "t5-tiny": ("amazon/chronos-t5-tiny", "t5", 34, 560, False, "Chronos-T5 tiny", "Apache 2.0"),
    "t5-small": ("amazon/chronos-t5-small", "t5", 185, 725, False, "Chronos-T5 small", "Apache 2.0"),
    "two-small": ("autogluon/chronos-2-small", "chronos2", 112, 700, True, "Chronos-2 small", "Apache 2.0"),
    "two": ("amazon/chronos-2", "chronos2", 478, 1153, True, "Chronos-2", "Apache 2.0"),
    "timesfm": ("google/timesfm-2.5-200m-pytorch", "timesfm", 925, 1900, False, "TimesFM 2.5", "Apache 2.0"),
}
# not run here: name, size in MB, package, licence, year, note
OTHERS = [("TTM r2 (TinyTimeMixers)", 3, "granite-tsfm", "Apache 2.0", 2024, "Smallest of all; fixed lengths of the window (512) and of the horizon (96)"),
          ("Moirai 2.0 small", 46, "uni2ts", "CC BY-NC 4.0", 2025, "Any number of series; not for commercial use"),
          ("Moirai 1.1 small", 55, "uni2ts", "CC BY-NC 4.0", 2024, "Any number of series; not for commercial use"),
          ("Lag-Llama", 39, "lag-llama", "Apache 2.0", 2023, "First open model that gives a distribution; built on lags"),
          ("FlowState", 36, "granite-tsfm", "Apache 2.0", 2025, "State space encoder; any sampling frequency"),
          ("TiRex", 141, "tirex-ts", "Own licence", 2025, "Built on xLSTM"),
          ("TabPFN-TS", 225, "tabpfn-time-series", "Own licence", 2025, "Table model used on calendar features; takes predictors"),
          ("Time-MoE 50M", 227, "transformers", "Apache 2.0", 2024, "Mixture of experts"),
          ("MOMENT small", 303, "momentfm", "MIT", 2024, "Also for missing values, outliers and classification"),
          ("Timer", 337, "transformers", "Apache 2.0", 2024, "Generative transformer"),
          ("Sundial", 513, "transformers", "Apache 2.0", 2025, "Draws paths by flow matching"),
          ("Toto", 605, "toto-ts", "Apache 2.0", 2025, "Trained on data from computer systems"),
          ("TimesFM 2.0", 3991, "timesfm", "Apache 2.0", 2024, "Earlier and larger version of TimesFM"),
          ("TimeGPT", None, "nixtla", "Paid service", 2023, "Runs on the servers of Nixtla; the series leaves your computer")]
RESERVE = 450
MEM = {}                                                                      # forecasts of this session
COLLECT = None
LAST = {}


def free():
    import psutil
    return psutil.virtual_memory().available / 2 ** 20


def here(k):
    """Are the weights on this computer?"""
    from huggingface_hub import try_to_load_from_cache
    r = try_to_load_from_cache(MODELS[k][0], "config.json")
    if not isinstance(r, str):
        return False
    d = os.path.dirname(r)
    return any(f.endswith((".safetensors", ".bin", ".ckpt")) and os.path.exists(os.path.join(d, f)) for f in os.listdir(d))


def fits(k):
    return free() - RESERVE >= MODELS[k][3]


def store():
    p = os.path.join(tempfile.gettempdir(), "forecast_studio_models")
    os.makedirs(p, exist_ok=True)
    return p


def _key(k, c, o):
    h = hashlib.sha256(f"{k}|{c['H']}|{o}".encode())
    for v in ("y", "X", "Xf"):
        if c.get(v) is not None:
            h.update(v.encode() + np.ascontiguousarray(c[v], float).tobytes())
    return h.hexdigest()[:32]


def run(k, C, o):
    """Forecasts for a list of windows. o: dtype, samples, pos, download."""
    K = [_key(k, c, sorted((a, b) for a, b in o.items() if a != "download")) for c in C]
    P = store()
    for q in K:
        f = os.path.join(P, q + ".npz")
        if q not in MEM and os.path.exists(f):
            try:
                with np.load(f) as z:
                    MEM[q] = z["m"], z["q"]
            except (OSError, ValueError, KeyError):
                pass
    todo = {q: c for q, c in zip(K, C) if q not in MEM}
    if todo:
        nm = MODELS[k][5]
        if not o.get("download") and not here(k):
            raise ModelError(f"{nm} is not on this computer yet ({MODELS[k][2]} MB). Allow the download in the options, or choose a model that is already here: {', '.join(MODELS[q][5] for q in MODELS if here(q)) or 'none'}.")
        if not fits(k):
            s = [MODELS[q][5] for q in MODELS if fits(q)]
            raise ModelError(f"{nm} needs about {MODELS[k][3]} MB of free memory plus a reserve of {RESERVE} MB; {free():.0f} MB are free now. Close other programs" + (f", or choose {' or '.join(s[:3])}." if s else "."))
        tau = [.1, .2, .3, .4, .5, .6, .7, .8, .9] if MODELS[k][1] in ("bolt", "timesfm") else [float(t) for t in TAUS]
        J = dict(id=MODELS[k][0], kind=MODELS[k][1], ctx=list(todo.values()), taus=tau, reserve=RESERVE, batch=8, dtype=o["dtype"], samples=o["samples"], pos=o["pos"], download=bool(o.get("download")))
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "job.pkl"), os.path.join(d, "out.npz")
            with open(a, "wb") as f:
                pickle.dump(J, f)
            e = dict(os.environ, OMP_NUM_THREADS="2", PYTHONUTF8="1", HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
            try:
                r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(os.path.dirname(os.path.abspath(__file__)), "fm_worker.py"), a, b], capture_output=True, text=True, timeout=900, env=e, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except subprocess.TimeoutExpired:
                raise ModelError(f"{nm} did not finish within 15 minutes. Choose a smaller model or fewer dates.")
            if r.returncode == 77:
                raise ModelError(f"The free memory ran low, so {nm} was closed before the computer slowed down. Close other programs or choose a smaller model.")
            if r.returncode or not os.path.exists(b):
                t = (r.stderr or "").strip().split("\n")[-1][:300]
                raise ModelError(f"{nm} could not be used. " + ("Install its package first: pip install " + {"timesfm": "timesfm[torch]"}.get(MODELS[k][1], "chronos-forecasting") + ". " if "ModuleNotFound" in t else "") + t)
            with np.load(b) as z:
                LAST[k] = float(z["peak"])
                for i, q in enumerate(todo):
                    MEM[q] = z[f"m{i}"], z[f"q{i}"]
        for q in todo:
            np.savez(os.path.join(P, q + ".npz"), m=MEM[q][0], q=MEM[q][1])
    return [MEM[q] for q in K]


class collect:
    """Inside: forecasts are only asked for. At the end one process answers all of them at once."""

    def __enter__(s):
        global COLLECT
        COLLECT = {}
        return s

    def __exit__(s, t, v, tb):
        global COLLECT
        J, COLLECT = COLLECT, None
        if t is None:
            for (k, o), C in J.items():
                run(k, C, dict(o))
        return False


def ask(k, C, o):
    if COLLECT is not None:
        COLLECT.setdefault((k, tuple(sorted(o.items()))), []).extend(C)
        return [(np.full(c["H"], c["y"][-1]), np.repeat(c["y"][-1:], 9 if MODELS[k][1] in ("bolt", "timesfm") else len(TAUS))[None].repeat(c["H"], 0)) for c in C]
    return run(k, C, o)


def forecast(y, H, d, o):
    k = o["model"]
    L = o["ctx"] or 2048
    use = MODELS[k][4] and o.get("cov", True) and d.X is not None and d.X.shape[1]
    def ctx(n):
        return dict(y=np.asarray(y[-n:], float), H=H, X=d.X[-n:] if use else None, Xf=d.Xf[:H] if use else None)
    q = dict(dtype=o["dtype"], samples=o.get("samples", 100), pos=bool(o.get("pos")) and (y > 0).all(), download=o["down"])
    Ls = [n for n in (24, 48, 96, 192, 384) if n < min(len(y), L)] if d.show else []
    C = [ctx(L)] + [ctx(n) for n in Ls] + ([ctx(L) | {"X": None, "Xf": None}] if use and d.show else [])
    R = ask(k, C, q)
    m, Q = R[0]
    own = MODELS[k][1] not in ("bolt", "timesfm")
    pt = []
    if d.show and COLLECT is None:
        pt.append(("table", pd.DataFrame([["Model", MODELS[k][5]], ["Source", MODELS[k][0]], ["Licence", MODELS[k][6]], ["Weights on disk", f"{MODELS[k][2]} MB"], ["Memory of its process, peak", f"{LAST[k]:.0f} MB" if k in LAST else "kept from an earlier run"], ["Free memory now", f"{free():.0f} MB"], ["Periods it saw", min(len(y), L)], ["Trained on your series", "no"], ["Predictors used", ", ".join(d.xn) if use else "none"]], columns=["Item", "Value"]).astype(str), "The model", "It ran in a process of its own, which has closed and returned its memory. Its answers are kept on disk, so the same question is not computed twice."))
        if Ls:
            D = {f"Last {n} periods": r[0] for n, r in zip(Ls, R[1:])} | {"All it may see": m}
            pt.append(("fan", D, "Forecasts when the model sees less of the past", "The model has no memory of your series: all it knows is this window."))
        if use:
            pt.append(("fan", {"With the predictors": m, "Without them": R[-1][0]}, "What the predictors change", ""))
        if not own:
            D = {f"{100 * (.1 + .1 * j):.0f}%": Q[:, j] for j in (0, 2, 4, 6, 8)}
            pt.append(("fan", D, "Quantiles that the model gives", "This model was trained on the quantiles 10% to 90%. The intervals of the page therefore come from the errors of the test period."))
    return Fc(m, q=np.maximum.accumulate(Q, 1) if own else None, label=f"{MODELS[k][5]}, {min(len(y), L)} periods seen", parts=pt, k=1)


def _opts(ks, v, cov):
    return [S("model", "Model", {k: f"{MODELS[k][5]} ({MODELS[k][2]} MB)" for k in ks}, v), I("ctx", "Periods it may see", 0, 0, 16384, "0: up to 2048")] + ([B("cov", "Use the predictors (Chronos-2 only)", True)] if cov else []) + [S("dtype", "Precision", {"half": "Half: half the memory", "full": "Full"}), B("pos", "Never below zero", False)] + ([I("samples", "Draws (Chronos-T5 only)", 100, 20, 1000, step=20)] if cov else []) + [B("down", "Allow the download when the model is not on this computer", False)]


ST = ["Measure the free memory; stop when the model does not fit.", "Start a process of its own; load the weights in half precision.", "Forecast from the last window and from all past dates in one go.", "Close the process, which returns its memory; keep the answers on disk.", "Compare with simple methods on the same dates."]


@method("fmchronos", "Chronos family", "fm", _opts(["bolt-small", "bolt-tiny", "bolt-base", "two", "two-small", "t5-tiny", "t5-small"], "bolt-small", True), "Ansari et al. (2024, 2025)", "chronos-forecasting; AutoGluon", "Language-type models trained on many series: Chronos-T5, Chronos-Bolt, Chronos-2", "Short series, many series, no time to tune. Compare it with the theta method first.", ST, "q̂_τ(y_{t+1:t+H}) = f_Θ(y_{t−L+1:t}),  Θ fixed", dict(season=1, nonlin=1, short=1), 1, 10, 1, ("ctx", [24, 48, 96, 0]))
def f_ch(y, H, d, o):
    return forecast(y, H, d, o)


@method("fmtimesfm", "TimesFM", "fm", _opts(["timesfm"], "timesfm", False), "Das et al. (2024)", "timesfm; BigQuery", "Decoder on pieces of the series, trained by Google", "As Chronos, with very long windows. It needs about 2 GB of free memory.", ST, "ŷ = f_Θ(patches of y),  Θ fixed", dict(season=1, nonlin=1, short=1), 0, 32, 1, ("ctx", [48, 96, 0]))
def f_tf(y, H, d, o):
    return forecast(y, H, d, o)
