"""Dummy variables made inside the app. They live in the session, not in the file, and every model can take them."""
import numpy as np
import pandas as pd
import streamlit as st

KIND = {"pulse": "Chosen periods only", "shift": "From a date to the end (level shift)", "range": "Between two dates", "trend": "Change of the trend from a date",
        "season": "One season", "cond": "When a series is above or below a value", "auto": "Unusual changes of a series, found by the app"}
MONTHS = "January February March April May June July August September October November December".split()


def _seasons(p):
    if p.freq == "M" and p.per == 12:
        return MONTHS
    return [f"Quarter {i + 1}" for i in range(4)] if p.freq == "Q" and p.per == 4 else [f"Position {i + 1}" for i in range(p.per)]


def _season(p, k):
    return (k + (int(p.t0) if p.freq in "MQ" and p.per == {"M": 12, "Q": 4}[p.freq] else 0)) % p.per


def values(p, d, k):
    """Values of the dummy d at the time codes k; k may lie after the sample."""
    k, g = np.asarray(k, int), d["kind"]
    if g == "pulse":
        return np.isin(k, d["at"]).astype(float)
    if g == "shift":
        return (k >= d["a"]).astype(float)
    if g == "range":
        return ((k >= d["a"]) & (k <= d["b"])).astype(float)
    if g == "trend":
        return np.maximum(k - d["a"] + 1., 0)
    if g == "season":
        return (_season(p, k) == d["a"]).astype(float)
    x = p.df.set_index("_t")[d["var"]].reindex(k).to_numpy(float)
    return np.where(np.isnan(x), np.nan, (x > d["v"]) if d["op"] == ">" else (x < d["v"])).astype(float)


def lasting(p, d, k):
    """True when the dummy changes the level for a large part of the sample, so that published bounds do not cover it."""
    v = values(p, d, k)
    return d["kind"] in ("shift", "trend") or (d["kind"] in ("range", "cond", "pulse") and np.nanmean(v != 0) > .1)


def describe(p, d):
    t = p.tlab
    return {"pulse": lambda: "1 in " + ", ".join(t(a) for a in d["at"][:6]) + (f" and {len(d['at']) - 6} more" if len(d["at"]) > 6 else ""), "shift": lambda: f"1 from {t(d['a'])}",
            "range": lambda: f"1 from {t(d['a'])} to {t(d['b'])}", "trend": lambda: f"1, 2, 3, ... from {t(d['a'])}", "season": lambda: f"1 in every {_seasons(p)[d['a']]}",
            "cond": lambda: f"1 when {d['var']} {d['op']} {d['v']:g}"}[d["kind"]]()


def have():
    return st.session_state.setdefault("dummies", {})


def _add(p, page, fix):
    s = st.session_state
    g = lambda n: s.get(f"{page}_mk{n}_{s.get('ver', 0)}")
    k, new, msg = g("dk"), [], None
    if k == "pulse":
        at = sorted(g("dat") or [])
        new = [(f"D{p.tlab(a)}", dict(kind=k, at=[a])) for a in at] if g("dsep") else [("D" + p.tlab(at[0]) + (f"+{len(at) - 1}" if len(at) > 1 else ""), dict(kind=k, at=at))] if at else []
    elif k in ("shift", "trend"):
        new = [(("DU" if k == "shift" else "DT") + p.tlab(a), dict(kind=k, a=a)) for a in sorted(g("dat") or [])]
    elif k == "range":
        a, b = g("da"), g("db")
        if a is not None and b is not None and a <= b:
            new = [(f"D{p.tlab(a)}_{p.tlab(b)}", dict(kind=k, a=a, b=b))]
        else:
            msg = "The first date must come before the last one."
    elif k == "season":
        new = [("D_" + _seasons(p)[a].replace("Quarter ", "Q").replace("Position ", "S")[:3], dict(kind=k, a=a)) for a in sorted(g("dse") or [])]
    elif k == "cond":
        w = float(g(f"dx{p.vars.index(g('dv'))}"))
        new = [(f"D_{g('dv')}{g('dop')}{w:.4g}", dict(kind=k, var=g("dv"), op=g("dop"), v=w))]
    elif k == "auto":
        q = p.df.set_index("_t")[g("dv")]
        x = q.diff()
        c = (x - x.median()).abs() / (1.4826 * (x - x.median()).abs().median() + 1e-300)
        c = c[c > g("dc")].sort_values(ascending=False).index[:10]
        new = [(f"D{p.tlab(a)}", dict(kind="pulse", at=[int(a)])) for a in sorted(c)]
        msg = None if new else f"No change of {g('dv')} is that large. Lower the limit."
    if not new and not msg:
        msg = "Choose at least one " + ("season." if k == "season" else "date.")
    typed = (g("dn") or "").strip()
    H, names = have(), []
    for i, (n, d) in enumerate(new):
        n = typed + (str(i + 1) if len(new) > 1 else "") if typed else n
        same = [a for a, b in H.items() if b == d]
        if same and not typed:
            names.append(same[0])
            continue
        n0, j = n, 2
        while n in p.vars or n in H:
            n, j = f"{n0}_{j}", j + 1
        v = values(p, d, p.df._t)
        if np.nanmax(v) == np.nanmin(v):
            msg = f"{n} would not change inside the sample, so it was not created."
            continue
        H[n] = d
        names.append(n)
    if fix and names:
        s[fix] = list(dict.fromkeys(list(s.get(fix) or []) + names))
    s[f"{page}_dmsg"] = (msg, names)


def _drop(key):
    s = st.session_state
    out = s.get(key) or []
    for n in out:
        have().pop(n, None)
    for k in [k for k in s if isinstance(k, str) and "_fix_" in k]:
        s[k] = [a for a in s[k] or [] if a not in out]
    s[key] = []


def maker(p, page, fix=None, preview=False):
    """Form that creates one or several dummies. fix: key of the list of regressors that receives them."""
    ver = st.session_state.get("ver", 0)
    K = lambda n: f"{page}_mk{n}_{ver}"
    T = [int(a) for a in p.df._t]
    c = st.columns([2.2, 2.6, 1.6, 1.1], vertical_alignment="bottom")
    k = c[0].selectbox("Type of dummy", [a for a in KIND if a != "season" or p.per > 1], format_func=KIND.get, key=K("dk"))
    if k in ("pulse", "shift", "trend"):
        c[1].multiselect("Dates", T, format_func=p.tlab, key=K("dat"), help="Type a date to find it. Several dates make several dummies.")
    elif k == "range":
        q = c[1].columns(2)
        q[0].selectbox("First period", T, len(T) // 2, format_func=p.tlab, key=K("da"))
        q[1].selectbox("Last period", T, min(len(T) // 2 + max(1, p.per), len(T) - 1), format_func=p.tlab, key=K("db"))
    elif k == "season":
        L = _seasons(p)
        c[1].multiselect("Seasons", list(range(p.per)), format_func=lambda i: L[i], key=K("dse"), help="Leave at least one season out: together they equal the constant.")
    else:
        q = c[1].columns([1.5, .8, 1] if k == "cond" else [1.5, 1.8])
        v = q[0].selectbox("Series", p.vars, key=K("dv"))
        if k == "cond":
            q[1].selectbox("Is", [">", "<"], format_func={">": "above", "<": "below"}.get, key=K("dop"))
            q[2].number_input("Value", value=float(np.nanmedian(p.df[v])), key=K(f"dx{p.vars.index(v)}"), format="%g")
        else:
            q[1].number_input("Limit, robust std. dev.", 2., 20., 4., .5, key=K("dc"), help="A change is unusual when it lies this many robust standard deviations from the median change. At most ten periods.")
    c[2].text_input("Name (optional)", key=K("dn"))
    c[3].button("Create", key=K("dadd"), icon=":material/add:", width="stretch", on_click=_add, args=(p, page, fix))
    if k == "pulse":
        st.toggle("A separate dummy for each date", True, key=K("dsep"))
    msg, names = st.session_state.pop(f"{page}_dmsg", (None, []))
    if msg:
        st.warning(msg)
    if names:
        st.success("Created: " + ", ".join(names) + ("." if not fix else ". Added to the regressors without a long-run effect."))
    H = have()
    if H:
        V = {n: values(p, d, T) for n, d in H.items()}
        st.dataframe(pd.DataFrame([{"Dummy": n, "Meaning": describe(p, d), "Periods different from zero": int(np.nansum(V[n] != 0))} for n, d in H.items()]), hide_index=True, width="stretch")
        c = st.columns([3, 1], vertical_alignment="bottom")
        c[0].multiselect("Remove dummies", list(H), key=K("dout"))
        c[1].button("Remove", key=K("ddel"), width="stretch", on_click=_drop, args=(K("dout"),), disabled=not st.session_state.get(K("dout")))
    return H
