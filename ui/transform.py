"""Form that transforms series. The new series live in the session, and every model can use them."""
import re
import numpy as np
import pandas as pd
import streamlit as st
from engine import transf as T
from . import dummy, plots as pl
from .data import DataError, to_excel, to_stata


def made():
    return st.session_state.setdefault("derived", [])


def replay(p, w=None):
    """Creates again every transformed series on fresh data. Items: series, transformation, parameters, name, remark."""
    keep = []
    for d in made():
        try:
            d[3], d[4] = p.derive(d[0], d[1], d[2], w)
            keep.append(d)
        except (DataError, KeyError, IndexError) as e:
            st.error(f"{d[3]} was removed. {e}")
    st.session_state["derived"] = keep


def store(p, y, t, name, source, say):
    """Adds a series that a page computed (periods t) to the data, like a transformed one. Returns a message, or None when done."""
    y = np.asarray(y, float)
    ok = np.isfinite(y)
    d = [source, "res", {"name": name, "say": say, "val": (tuple(p.tlab(a) for a in np.asarray(t)[ok]), tuple(float(a) for a in y[ok]))}, None, ""]
    if not name:
        return "Type a name."
    if name in (st.session_state.get("dummies") or {}) or name in getattr(p, "raw", []) or any(a[3] == name and a[1] != "res" for a in made()):
        return f"{name} already exists. Type another name."
    old = next((i for i, a in enumerate(made()) if a[3] == name), None)
    try:
        d[3], d[4] = p.derive(*d[:3])
    except DataError as e:
        return str(e)
    if old is None:
        made().append(d)
    elif made()[old][:3] != d[:3]:                            # another version of the same name: stored results are out of date
        made()[old] = d
        s = st.session_state
        s["remade"] = s.get("remade", 0) + 1
        s["sample_sig"] = (*s["sample_sig"][:6], s["remade"])


def _users(names):
    """The names and every series that was made from them."""
    out = set(names)
    while True:
        more = {d[3] for d in made() if d[0] in out or d[2].get("on") in out} | out
        if more == out:
            return out
        out = more


def _clean(names):
    """Takes the names out of the choices that the pages remember."""
    s = st.session_state
    for k in [k for k in s if isinstance(k, str) and not k.startswith("res_")]:
        v = s[k]
        if isinstance(v, list) and any(isinstance(a, str) and a in names for a in v):
            s[k] = [a for a in v if a not in names]
        elif isinstance(v, str) and v in names:
            s.pop(k, None)


def _remove(p, key):
    """Runs before the page is drawn again, so the choices of every page can still change."""
    s = st.session_state
    out = _users(s.get(key) or [])
    s["derived"] = [d for d in made() if d[3] not in out]
    p.drop(out)
    _clean(out)


def _params(p, op, vs, K):
    """Widgets of the parameters that the transformation needs."""
    need, k = T.OPS[op][3].split(), {}
    if not need:
        return k
    c = st.columns(max(2, len(need) + 1), vertical_alignment="bottom")
    for q, w in zip(need, c):
        if q == "l":
            d = {"lag": 1, "lead": 1, "ma": max(p.per, 3), "cma": max(p.per, 3), "msum": max(p.per, 2), "rsd": max(p.per, 6), "hampel": max(3, p.per // 2), "rollz": max(3 * p.per, 20), "rollrs": max(3 * p.per, 20), "rollmm": max(3 * p.per, 20), "expz": max(3 * p.per, 20)}.get(op, max(p.per, 1))
            k["l"] = int(w.number_input("Periods on each side" if op == "hampel" else "First window, periods" if op == "expz" else "Periods", 5 if op == "rollrs" else 3 if op in ("rollz", "rollmm", "expz") else 2 if op in ("ma", "cma", "msum", "rsd") else 1, max(5, len(p.df) - 3), min(d, max(5, len(p.df) // 2)), key=K("l" + op)))
        elif q == "c":
            lab, d, st_ = {"lnc": ("Constant added", 1., 1.), "pow": ("Power", 2., .5), "bc": ("λ", 0., .1), "fd": ("Order of differencing d", .4, .05), "ewm": ("Weight of the present, α", .3, .05), "mul": ("Multiply by", 100., 1.), "mmc": ("Largest value of the new series", 100., 1.)}[op]
            k["c"] = float(w.number_input(lab, value=d, step=st_, key=K("c" + op), format="%g"))
        elif q == "th":
            k["th"] = float(w.number_input("Scale θ", 1e-9, value=1., format="%g", key=K("th"), help="θ = 1 is the usual form, asinh x. The result depends on the unit of x; θ sets where the curve turns from a line into a logarithm."))
        elif q == "q":
            k["q"] = float(w.number_input("Share left out at each end, %" if op == "rq" else "Share limited at each end, %", .1, 40. if op == "rq" else 25., 10. if op == "rq" else 1., .5, key=K("q" + op)))
        elif q == "u":
            hi = float(np.nanmax(p.df[vs].to_numpy(float))) if vs else 1.
            k["u"] = float(w.selectbox("The data are", [1., 100.], int(hi > 1), format_func={1.: "Between 0 and 1", 100.: "In per cent, 0 to 100"}.get, key=K(f"u{int(hi > 1)}")))
        elif q == "m":
            k["m"] = w.selectbox("The transformed series follows", ["rw", "ct", "c"], format_func=T.RT.get, key=K("m"), help="The parameter makes the errors of this model as normal and even as possible. A random walk suits trending series: only its changes count.")
        elif q == "b":
            N = [int(a) for a in p.df._t]
            k["b"] = w.selectbox("Base period", N, format_func=p.tlab, key=K("b"))
        elif q == "o":
            k["on"] = w.selectbox("Second series", p.vars, min(1, len(p.vars) - 1), key=K("o"))
    return k


def maker(p, page, preview=True):
    """Kind, transformation, parameters, preview and the list of what was made."""
    s = st.session_state
    K = lambda n: f"{page}_tr{n}_{s.get('ver', 0)}"
    c = st.columns([2.2, 1.6, 2.4], vertical_alignment="bottom")
    vs = c[0].multiselect("Series to transform", p.vars, key=K("v"))
    g = c[1].selectbox("Kind", T.ORDER, format_func=lambda i: T.G[i], key=K("g"))
    op = c[2].selectbox("Transformation to create", [a for a, b in T.OPS.items() if b[0] == g], format_func=lambda a: T.OPS[a][1], key=K(f"op{g}"))
    k = _params(p, op, vs, K)
    q = T.OPS[op]
    st.caption(f"New series: {q[6]}. " + (f"Back to the original: {q[7]}. " if q[7] else "") + q[8])
    c = st.columns([2.4, 1.2, 1.4], vertical_alignment="bottom")
    nm = c[0].text_input("Name (optional)", key=K(f"n{len(made())}"), placeholder=T.name(op, vs[0] if vs else "series", k), disabled=len(vs) != 1).strip()
    if nm and len(vs) == 1:
        k["name"] = nm
    go = c[1].button("Add to the data", key=K("go"), icon=":material/add:", type="primary", width="stretch", disabled=not vs)
    look = c[2].toggle("Preview", preview, key=K("pv"))
    if go:
        ok = []
        for v in vs:
            d = [v, op, dict(k), None, ""]
            try:
                n = T.name(op, v, k)
                if n in (s.get("dummies") or {}):
                    raise DataError(f"A dummy variable is already called {n}. Type another name.")
                if any(a[3] == n and a[:3] != d[:3] for a in made()):
                    raise DataError(f"{n} already exists. Type another name.")
                d[3], d[4] = p.derive(v, op, k)
                if d not in made():
                    made().append(d)
                old = s.setdefault("names", {})
                if old.setdefault((s.get("ver", 0), d[3]), repr(d[:3])) != repr(d[:3]):       # the name now means another series: stored results are out of date
                    old[(s.get("ver", 0), d[3])] = repr(d[:3])
                    s["remade"] = s.get("remade", 0) + 1
                    s["sample_sig"] = (*s["sample_sig"][:6], s["remade"])
                ok.append(d[3] + (f" ({d[4]})" if d[4] else ""))
            except DataError as e:
                s.setdefault(K("bad"), []).append(str(e))
        s[K("ok")] = ok
        st.rerun()
    for m in s.pop(K("bad"), []):
        st.error(m)
    m = s.pop(K("ok"), None)
    if m:
        st.success("Added to the data: " + ", ".join(m) + ". Every model lists the new series, and the file with the new columns can be downloaded below.")
    if look and vs:
        x, F = [], getattr(p, "full", p.df)
        w = np.isin(F._t, p.df._t)
        for v in vs[:3]:
            try:
                y, n, say = p.new(v, op, k)
                x += [(v, F[v].to_numpy(float)[w]), (n + (f", {say}" if say else ""), y[w])]
            except DataError as e:
                st.warning(str(e))
        if x:
            st.plotly_chart(pl.panels(p.time(F._t[w]), [a[1] for a in x], [a[0] for a in x], zero=False, nc=2, h=190), key=K("fig"), config={"displaylogo": False})
    if made():
        st.dataframe(notes().drop(columns="Back to the original"), hide_index=True, width="stretch")
        c = st.columns([3, 1], vertical_alignment="bottom")
        out = c[0].multiselect("Remove created series", [d[3] for d in made()], key=K("out"), help="Series made from a removed one are removed as well.")
        c[1].button("Remove", key=K("del"), width="stretch", disabled=not out, on_click=_remove, args=(p, K("out")))
        save(p, page)


def notes():
    return pd.DataFrame([{"New series": d[3], "Made from": d[0] + (f" and {d[2]['on']}" if d[2].get("on") else ""), "Transformation": T.OPS[d[1]][1], "Formula": T.OPS[d[1]][6], "Back to the original": T.OPS[d[1]][7] or "", "Remark": d[4]} for d in made()])


def save(p, page):
    """Downloads the file of the user with the created series as new columns."""
    s = st.session_state
    H, raw = dict(s.get("dummies") or {}), s.get("raw")
    if raw is None or not (made() or H):
        return
    key = f"{page}_sv{s.get('ver', 0)}"
    st.markdown("**Download the data with the new columns**")
    if H and made() and not st.toggle("Include the dummy variables", True, key=key + "d"):
        H = {}
    new = [d[3] for d in made()]
    say = {d[3]: f"{T.OPS[d[1]][1]} of {d[0]}" + (f" and {d[2]['on']}" if d[2].get("on") else "") + (f", {d[4]}" if d[4] else "") for d in made()} | {n: "Dummy, " + dummy.describe(p, d) for n, d in H.items()}
    data = lambda: p.merged(raw, new, {n: (lambda k, d=d: dummy.values(p, d, k)) for n, d in H.items()})
    N = notes()
    if H:
        N = pd.concat([N, pd.DataFrame([{"New series": n, "Transformation": "Dummy variable", "Formula": dummy.describe(p, d)} for n, d in H.items()])], ignore_index=True).fillna("")
    stem = (re.sub(r"[^\w-]+", "_", re.sub(r"\.\w{2,7}$", "", str(s.get("file") or "data"))).strip("_") or "data") + "_new"
    c = st.columns(3)
    c[0].download_button("Excel", lambda: to_excel(data(), N), stem + ".xlsx", key=key + "x", width="stretch", icon=":material/table_view:", type="primary", on_click="ignore")
    c[1].download_button("CSV", lambda: data().to_csv(index=False).encode("utf-8-sig"), stem + ".csv", "text/csv", key=key + "c", width="stretch", icon=":material/description:", on_click="ignore")
    c[2].download_button("Stata", lambda: to_stata(data(), say), stem + ".dta", key=key + "s", width="stretch", icon=":material/dataset:", on_click="ignore")
    st.caption(f"Your file as it is, {len(raw):,} rows and {len(raw.columns)} columns, with {len(new) + len(H)} new column{'s' * (len(new) + len(H) != 1)} on the right: {', '.join(new + list(H))}. The Excel file has a second sheet with the formulas.")
