"""One frame for every method: options, computation, tabs with tests before, estimates, tests after, figures, saving.

A page is described by its options and by a function that fills an Out; the frame draws it.
Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import json
import os
import types
import numpy as np
import pandas as pd
import streamlit as st
from engine.base import ModelError
from ui import data as dt
from ui.kit import Opt, header, report, run
from ui.report import Report, cell, pval, stars

DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "sample_data")
EX = json.load(open(os.path.join(DIR, "examples.json"), encoding="utf8"))
AX = lambda t, k: f"<a href='https://arxiv.org/abs/{k}' target='_blank'>{t}</a>"
D = lambda t, d: "<a href='" + (d if d.startswith("http") else "https://doi.org/" + d) + f"' target='_blank'>{t}</a>"


def peq(p):
    """p-value inside a sentence."""
    v = pval(p)
    return "p " + ("< " + v.lstrip("<").strip() if "<" in v else "= " + v)


PAGES = {}


def short(v):
    """A number for a card."""
    if v is None or isinstance(v, (int, np.integer)):
        return "–" if v is None else f"{v:,}"
    v = float(v)
    if not np.isfinite(v):
        return "–"
    a = abs(v)
    return f"{v:,.0f}" if a >= 1000 or v == round(v) else f"{v:,.1f}" if a >= 100 else f"{v:.3f}"


# ==================================================================== results
class Out:
    """What a page shows: tabs with cards, tables, figures and remarks. Figures are functions, so that they follow the chosen style."""

    def __init__(self):
        self.tabs, self.top, self.main = [], [], None
        self._at = self.top

    def tab(self, name):
        for n, items in self.tabs:
            if n == name:
                self._at = items
                return self
        self.tabs.append((name, []))
        self._at = self.tabs[-1][1]
        return self

    def head(self):
        self._at = self.top
        return self

    def cards(self, d):
        self._at.append(("cards", {k: v if isinstance(v, str) else pval(v) if k.startswith("p-value") else short(v) for k, v in d.items()}))

    def table(self, d, title, note="", digits=4, numbers=None):
        if "Value" in d.columns and pd.api.types.is_float_dtype(d["Value"]):     # counts among other numbers: 10 and not 10.0000
            v = [int(q) if np.isfinite(q) and q == round(q) and abs(q) < 1e9 else q for q in d["Value"]]
            d = d.assign(Value=pd.Series(v, index=d.index, dtype=object))
        self._at.append(("table", d, title, note, digits, numbers))

    def fig(self, f, title, note="", data=None):
        c = getattr(f, "__closure__", None)
        if c:                                                                               # the figure keeps the values of this moment
            def hold(q):
                try:
                    return types.CellType(q.cell_contents)
                except ValueError:
                    return q
            f = types.FunctionType(f.__code__, f.__globals__, f.__name__, f.__defaults__, tuple(hold(q) for q in c))
        self._at.append(("fig", f, title, note, data))

    def note(self, text, kind="info"):
        self._at.append(("note", text, kind))

    def good(self, text):
        self.note(text, "success")

    def bad(self, text):
        self.note(text, "warning")

    def call(self, fn, *a, **k):
        """A part that draws itself: fn(R, ...)."""
        self._at.append(("call", fn, a, k))

    def links(self, keys, text=""):
        self._at.append(("links", list(keys), text))

    def tests(self, rows, title, note=""):
        """rows from T(): test, null hypothesis, statistic, distribution, p-value and what it says."""
        rows = [r for r in rows if r]
        if rows:
            self.table(pd.DataFrame(rows, columns=["Test", "Null hypothesis", "Statistic", "Distribution", "p-value", "Reading"]), title, note)

    def try_(self, what, fn, *a, **k):
        """A part that some data do not allow leaves a remark and not an error."""
        try:
            return fn(*a, **k)
        except ModelError as e:
            self.note(f"{what}: {e}", "info")
        except (np.linalg.LinAlgError, ValueError, IndexError, ZeroDivisionError, FloatingPointError, KeyError) as e:
            self.note(f"{what}: this part could not be computed with these data and options ({type(e).__name__}).", "info")


def T(name, h0, stat, dist, p, yes="Rejected at 5%", no="Not rejected at 5%", a=.05):
    p = float(p) if p is not None else np.nan
    return [name, h0, float(stat) if stat is not None else np.nan, dist, p, "–" if not np.isfinite(p) else yes if p < a else no]


# ==================================================================== the frame
def render(R, out):
    def draw(items):
        for it in items:
            if it[0] == "cards":
                R.cards(it[1])
            elif it[0] == "table":
                R.table(*it[1:4], digits=it[4], numbers=it[5])
            elif it[0] == "fig":
                R.fig(it[1]() if callable(it[1]) else it[1], it[2], it[3], it[4])
            elif it[0] == "links":
                pg = st.session_state["pages"]
                k = [q for q in it[1] if q in pg]
                if k:
                    if it[2]:
                        st.markdown(f"**{it[2]}**")
                    for c, q in zip(st.columns(max(len(k), 3)), k):
                        c.page_link(pg[q])
            elif it[0] == "call":
                it[1](R, *it[2], **it[3])
            else:
                R.note(it[1], it[2])
    draw(out.top)
    if out.tabs:
        for t, (_, items) in zip(st.tabs([n for n, _ in out.tabs]), out.tabs):
            with t:
                draw(items)


def load_example(name):
    """Puts an example in the session."""
    e = EX[name]
    s = st.session_state
    raw = dt.read(name + ".csv", open(os.path.join(DIR, name + ".csv"), "rb").read())
    s["raw"], s["file"], s["ver"], s["derived"], s["example"], s["dummies"] = raw, e["title"], s.get("ver", 0) + 1, [], name, {}
    for k in [k for k in s if k.startswith("res_") or k in ("panel", "sample_sig")]:
        del s[k]
    p = dt.Series(raw, e.get("time"))
    p.per = e.get("season", p.per)
    p.example = name
    s["panel"], s["sample_sig"] = p, (s["ver"], name)


def need(key, example, also=()):
    """The series in use, or a way to the example."""
    x = st.session_state.get("panel")
    if x is not None and getattr(x, "example", None) in (None, example, *also):
        return x
    c = st.container(horizontal=True, vertical_alignment="center", border=True, key=f"opt_need_{key}")
    c.markdown("No data are loaded yet." if x is None else "Another example suits this method better: " + EX[example]["title"] + ".")
    if c.button("Load the example for this method", icon=":material/science:", key=f"ex_{key}", type="primary" if x is None else "secondary"):
        load_example(example)
        st.rerun()
    if x is None:
        c.page_link(st.session_state["pages"]["data"], label="My data", icon=":material/upload_file:")
        st.stop()
    return x


def page(key, title, icon, desc, text, ref, cmd, example, opts, calc, label="Run", also=()):
    """opts(o, x) draws the choices and returns them; calc(out, x, a, cb) fills the results. example None: the page works with its own tables and needs no data."""
    def f():
        header(title, icon, text, ref, cmd)
        x = need(key, example, also) if example else None
        o = Opt(key, x)
        with st.container(border=True, key=f"opt_{key}"):
            a = opts(o, x)

        def go(cb):
            out = Out()
            with np.errstate(all="ignore"):
                calc(out, x, a, cb)
            return out
        r = run(o, go, label)
        if r:
            R = report(o, r, title)
            render(R, r["out"])
            R.export()
    f.__name__ = "page_" + key
    PAGES[key] = (key, f, title, icon, key, desc)
    f.example, f.ref = example, ref
    return f
