"""Shared pieces of every model page: header, options, running a model, responses."""
import contextlib
import functools
import importlib
import threading
import time
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx
from engine.base import ModelError
from . import plots as pl
from .report import Report, coef_table, cell

P = "session"


def _guard():
    """Parallel routines of several users may run together only with OpenMP or TBB. Without them, the models wait for each other."""
    for m in ("omppool", "tbbpool"):
        try:
            importlib.import_module("numba.np.ufunc." + m)
            return contextlib.nullcontext()
        except Exception:
            pass
    return threading.RLock()


GUARD = _guard()


def header(title, icon, text, ref="", command=""):
    st.html(f"<div class='pv-head'><h1>{title}</h1><p>{text}</p><div class='pv-ref'>{ref}{' · Also in: ' + command if command else ''}</div></div>")


def panel():
    p = st.session_state.get("panel")
    if p is None:
        st.info("Load a data set first, or take the example: monthly sales of a shop with a trend, a season and an unusual month.")
        if st.button("Load the example", icon=":material/science:", key="panel_example"):
            from views.page import load_example
            load_example("sales")
            st.rerun()
        st.page_link(st.session_state["pages"]["data"], label="Go to the data page", icon=":material/upload_file:")
        st.stop()
    return p


class Opt:
    """Widgets that keep their value when the reader moves between pages; labels and values go to the export."""

    def __init__(self, page, ctx):
        self.page, self.ctx, self.val, self.lab = page, ctx, {}, {}

    def k(self, n):
        return f"{self.page}_{n}_{st.session_state.get('ver', 0) if self.ctx is not None else 'own'}"

    def _r(self, n, label, v, show=None):
        self.val[n], self.lab[label] = v, show if show is not None else v
        return v

    def int(self, c, n, label, v, lo=0, hi=None, help=None, step=1, off=False):
        v = max(v, lo) if hi is None else min(max(v, lo), max(lo, hi))                    # short samples lower the limit
        return self._r(n, label, c.number_input(label, lo, hi, v, step, key=self.k(n), help=help, persist_state=P, disabled=off))

    def num(self, c, n, label, v, lo=None, hi=None, help=None, step=None, fmt=None, off=False):
        return self._r(n, label, c.number_input(label, lo, hi, float(v), step, fmt, key=self.k(n), help=help, persist_state=P, disabled=off))

    def sel(self, c, n, label, opts, help=None, index=0, off=False):
        """opts: list, or dict value -> label."""
        d = opts if isinstance(opts, dict) else {x: str(x) for x in opts}
        v = c.selectbox(label, list(d), index, format_func=lambda x: d.get(x, str(x)), key=self.k(n), help=help, persist_state=P, disabled=off)
        return self._r(n, label, v, d.get(v, v))

    def seg(self, c, n, label, opts, help=None, default=None):
        d = opts if isinstance(opts, dict) else {x: str(x) for x in opts}
        v = c.segmented_control(label, list(d), default=default or list(d)[0], format_func=lambda x: d[x], key=self.k(n), help=help, required=True, persist_state=P)
        return self._r(n, label, v, d[v])

    def tog(self, c, n, label, v=False, help=None, off=False):
        x = c.toggle(label, v, key=self.k(n), help=help, persist_state=P, disabled=off)
        return self._r(n, label, x, "yes" if x else "no")

    def multi(self, c, n, label, opts, default=(), help=None, names=None, mx=None, off=False):
        v = c.multiselect(label, opts, list(default) or None, format_func=(lambda x: names[x]) if names else str, key=self.k(n), help=help, max_selections=mx, disabled=off, persist_state=P)
        return self._r(n, label, v, ", ".join(names[x] if names else str(x) for x in v) or "none")

    def text(self, c, n, label, v, help=None):
        return self._r(n, label, c.text_input(label, v, key=self.k(n), help=help, persist_state=P))

    def nums(self, c, n, label, v, count=None, lo=None, hi=None, help=None):
        """A list of numbers typed with spaces."""
        s = self.text(c, n, label, v, help)
        try:
            x = [float(a) for a in s.replace(";", " ").replace(",", " ").split()]
        except ValueError:
            c.error("Type numbers separated by spaces, for example: " + v)
            st.stop()
        if not x and not v:                                 # an optional list
            return []
        if (count and len(x) != count) or not x or (lo is not None and min(x) <= lo) or (hi is not None and max(x) >= hi):
            c.error(f"Expected {count or 'one or more'} numbers" + (f" between {lo} and {hi}" if hi is not None else "") + f", for example: {v}")
            st.stop()
        return x

    # -------------------------------------------------------- common choices
    def model(self, n=2, mn=2, mx=None, det=True, lags=1, order=True):
        """Variables, lags and deterministic terms."""
        c = st.columns([3, 1, 1.3] if det else [3, 1])
        v = self.multi(c[0], "vars", "Endogenous variables", self.ctx.vars, self.ctx.vars[:n], mx=mx,
                       help="The order matters for recursive (Cholesky) shocks: a variable reacts within the period only to the variables placed before it." if order else None)
        p = self.int(c[1], "lags", "Lags", lags, 1, 24) if lags else None
        d = self.sel(c[2], "det", "Deterministic terms", {1: "Constant", 2: "Constant and trend", 0: "None"}) if det else 1
        if len(v) < mn:
            st.warning(f"Choose at least {mn} variable{'s' if mn > 1 else ''}.")
            st.stop()
        return v, p, d

    def band(self, c, v=95):
        return self.sel(c, "level", "Band level, %", [68, 80, 90, 95, 99], index=[68, 80, 90, 95, 99].index(v))

    def chain(self, draws, burn, thin):
        c = st.columns(4)
        a = self.int(c[0], "draws", "Draws after burn-in", draws, 100, 500000, step=500)
        b = self.int(c[1], "burn", "Burn-in draws", burn, 0, 500000, step=500)
        t = self.int(c[2], "thin", "Keep one draw in", thin, 1, 100)
        s = self.int(c[3], "seed", "Random seed", 1, 0, 2 ** 31 - 1)
        return dict(draws=a, burn=b, thin=t, seed=s)


def advanced(label="More options"):
    return st.expander(label, icon=":material/tune:")


def run(o, fn, label="Run the model", note="", key="main", extra=None):
    """Button, progress bar, stored result. fn(cb) does the work."""
    k = f"res_{o.page}_{key}"
    sig = repr((o.val, extra, st.session_state.get("sample_sig") if o.ctx is not None else None))
    c = st.container(horizontal=True, vertical_alignment="center", gap="medium")
    go = c.button(label, type="primary", key=f"btn_{k}", icon=":material/play_arrow:")
    if note:
        c.caption(note, width="stretch")
    if go:
        bar = st.progress(0., "Working. The first run of a Bayesian or bootstrap model also compiles it, which can take up to a minute.")
        last, ctx = [0., time.time()], get_script_run_ctx()

        def cb(x):
            if get_script_run_ctx(suppress_warning=True) is None:      # called from a worker thread
                add_script_run_ctx(threading.current_thread(), ctx)
            x = float(min(max(x, 0), 1))
            if time.time() - last[1] > .2 or x == 1:
                last[:] = x, time.time()
                bar.progress(x, f"Working: {100 * x:.0f}%" if x else "Working. The first run of this model also compiles it, which can take up to a minute.")
        t = time.time()
        try:
            with GUARD:
                out = fn(cb)
            st.session_state[k] = dict(out=out, sig=sig, lab=dict(o.lab), val=dict(o.val), secs=time.time() - t, ctx=o.ctx)
        except ModelError as e:
            st.session_state.pop(k, None)
            st.error(str(e), icon=":material/error:")
        except ModuleNotFoundError as e:
            st.session_state.pop(k, None)
            st.error(f"This choice needs the package “{e.name}”, which is not installed here. Install it with: pip install {dict(sklearn='scikit-learn', pywt='PyWavelets').get(e.name, e.name)}", icon=":material/extension_off:")
        except (np.linalg.LinAlgError, ZeroDivisionError, FloatingPointError, ValueError, IndexError) as e:
            st.session_state.pop(k, None)
            st.error("The model could not be estimated with these choices. Usual reasons: too few periods for the lags, variables that are nearly collinear, "
                     "or a series that does not vary.", icon=":material/error:")
            st.caption(f"Technical message: {type(e).__name__}: {e}")
        finally:
            bar.empty()
    r = st.session_state.get(k)
    if r and r["sig"] != sig:
        st.warning("The options or the data have changed since these results were computed. Run the model again to update them.", icon=":material/sync_problem:")
    return r


def report(o, r, title):
    x = r["ctx"]
    m = ({"Data": "Tables of this page"} if x is None else {"Data": f"{st.session_state.get('file', '')}, {x.tlab(x.df._t.min())} to {x.tlab(x.df._t.max())}, {len(x.df)} periods"}) | {k: v for k, v in r["lab"].items()}
    st.divider()
    st.caption(f"Computed in {r['secs']:.1f} seconds.")
    R = Report(o.page, title, m)
    st.session_state["_last_report"] = R
    return R


def exported(f):
    """The page, followed by the export panel when the page did not draw it."""
    @functools.wraps(f)
    def g():
        st.session_state["_last_report"] = None
        f()
        R = st.session_state.pop("_last_report", None)
        if R is not None and not R.done:
            R.export()
    return g


def frame(A, cols):
    return pd.DataFrame(np.asarray(A)[:, :len(cols)], columns=cols)


def irf_view(o, R, d, sn, rn, title, bandname, units=None, extra=None, outer=None, ytitle="Response", key="irf", est="Estimate", maxs=3, maxr=6, steps=None):
    """Choices, figure and table of impulse responses. sn, rn: dictionaries index -> name."""
    d = d.copy()
    d[["shock", "response", "step"]] = d[["shock", "response", "step"]].astype(int)
    c = st.columns(2)
    sh = c[0].multiselect("Shocks to show", list(sn), list(sn)[:min(maxs, len(sn))], format_func=lambda i: sn[i], key=o.k(key + "s"), persist_state=P)
    rs = c[1].multiselect("Responses to show", list(rn), list(rn)[:min(maxr, len(rn))], format_func=lambda i: rn[i], key=o.k(key + "r"), persist_state=P)
    if not sh or not rs:
        st.info("Choose at least one shock and one response.")
        return
    if len(sh) * len(rs) > 48:
        st.info("That is more than 48 small figures. Choose fewer shocks or responses.")
        return
    dat = d[d.shock.isin(sh) & d.response.isin(rs)].copy()
    dat["shock"], dat["response"] = dat.shock.map(sn), dat.response.map(rn)
    dat = dat.rename(columns=dict(shock="Shock", response="Response", step="Horizon", est=est, lo="Lower", hi="Upper"))
    R.fig(pl.irf(d, sh, rs, sn, rn, bandname, extra, outer, units, ytitle, est), title, data=dat)
    hs = [h for h in (0, 1, 2, 4, 8, 12, 16, 20, 24, 40) if h <= d.step.max()]
    I = d.set_index(["shock", "response", "step"])
    for u in range(0, len(sh), 4):
        rows = []
        for r in rs:
            for h in hs:
                w = {"Response": rn[r], "Horizon": str(h)}
                for s in sh[u:u + 4]:
                    a = I.loc[(s, r, h)]
                    w[sn[s]] = cell(a.est, 3) + (f" [{cell(a.lo, 3)}, {cell(a.hi, 3)}]" if np.isfinite(a.lo) else "")
                rows.append(w)
        R.table(pd.DataFrame(rows), title + ": selected horizons" + (f", part {u // 4 + 1}" if len(sh) > 4 else ""), f"{est}, {bandname.lower()} in brackets.")


def unit_irf(IU, K, H):
    """Function (shock, response) -> units x steps from the flattened unit responses."""
    A = np.asarray(IU).reshape(len(IU), -1, K, H + 1)
    return lambda s, r: A[np.isfinite(A[:, s, r]).all(1), s, r]


def bic(R, ic, khat, names, title="Number of common factors"):
    d = frame(np.column_stack([np.arange(len(ic)), ic]), ["Factors"] + names)
    d["Factors"] = d["Factors"].astype(int)
    R.table(d, title + ": information criteria", "Bai and Ng (2002). Chosen number: " + ", ".join(f"{n} {int(k)}" for n, k in zip(names, khat)) + ".")
    pc, icp = names[:3], names[3:]
    R.fig(pl.panels(np.arange(len(ic)), [ic[:, j] for j in range(6)], names, xtitle="Number of factors", zero=False, h=170), title + ": criteria by number of factors")


def cdtab(cd, names, cols=("Residuals",)):
    """Pesaran CD results; four columns per block."""
    out = {"Equation": names}
    for b, lab in enumerate(cols):
        for j, x in enumerate(("CD", "p-value", "mean corr.", "mean |corr.|")):
            out[f"{lab}: {x}"] = cd[:, 4 * b + j]
    return pd.DataFrame(out)


def diagtab(diag, names):
    return pd.DataFrame({"Chain": names, "10th autocorrelation": diag[:, 0], "Geweke z": diag[:, 1]})
