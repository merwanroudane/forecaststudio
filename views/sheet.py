"""Tables that the reader fills in, pastes or loads. They stay when the reader moves to another page."""
import io
import numpy as np
import pandas as pd
import streamlit as st
from engine.base import ModelError


def sheet(o, n, label, d, tag="", rows="fixed", help="", cfg=None, hide=True, height="content", load=True, digits=None):
    """d: the table at the start. tag: the table begins anew when it changes (names of rows, for example)."""
    s = st.session_state
    K = o.k(f"{n}_{abs(hash((str(tag), tuple(map(str, d.columns))))) % 10 ** 8}")
    v = s.get("v" + K, 0)
    c = st.columns([5, 1.7, 1.6], vertical_alignment="bottom")
    c[0].markdown(f"**{label}**" + (f"  \n{help}" if help else ""))
    if load:
        with c[1].popover("From a file", icon=":material/upload:", width="stretch"):
            st.caption("CSV or Excel with the same columns in the same order. A block of cells can also be pasted into the table.")
            u = st.file_uploader("Table", ["csv", "xlsx", "txt"], key=f"u{K}_{v}", label_visibility="collapsed")
            if u is not None:
                try:
                    q = pd.read_excel(u) if u.name.lower().endswith("xlsx") else pd.read_csv(io.BytesIO(u.getvalue()), sep=None, engine="python")
                    if q.shape[1] != d.shape[1] or rows == "fixed" and len(q) != len(d):
                        st.error(f"The table needs {d.shape[1]} columns" + (f" and {len(d)} rows" if rows == "fixed" else "") + f"; the file has {q.shape[1]} and {len(q)}.")
                    else:
                        q.columns = d.columns
                        for k in d.columns:
                            if pd.api.types.is_numeric_dtype(d[k]):
                                q[k] = pd.to_numeric(q[k], errors="coerce")
                        s["b" + K], s["v" + K] = q, v + 1
                        s.pop("e" + K, None)
                        st.rerun()
                except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as e:
                    st.error(f"The file could not be read: {e}")
    if ("b" + K in s or "e" + K in s) and c[2].button("Start again", key=f"r{K}", icon=":material/restart_alt:", width="stretch"):
        for q in "be":
            s.pop(q + K, None)
        s["v" + K] = v + 1
        st.rerun()
    W = f"{K}_{v}"
    if W not in s:                                                             # the page was left and opened again: go on with the last state
        s["b" + K] = s.get("e" + K, s.get("b" + K, d))
    r = st.data_editor(s.get("b" + K, d), key=W, num_rows=rows, hide_index=hide, column_config=cfg, height=height, width="stretch")
    s["e" + K] = r
    o._r(n, label, tuple(map(tuple, r.astype(object).where(r.notna(), None).to_numpy())), "table")
    return r


def names(o, c, n, label, v, lo=2, hi=20, help="Names separated by ;"):
    """A list of names in one line."""
    s = o.text(c, n, label, "; ".join(v), help)
    q = [a.strip() for a in s.split(";") if a.strip()]
    if len(q) < lo or len(q) > hi or len(set(q)) < len(q):
        c.error(f"Give {lo} to {hi} different names, separated by ;")
        st.stop()
    return q


def square(o, n, label, nm, V, cols=None, help="", lo=0, hi=3, step=1, tag=""):
    """A matrix with names. V: start values or a function (i, j) -> value."""
    cols = cols or nm
    V = np.asarray(V, float) if not callable(V) else np.array([[V(i, j) for j in range(len(cols))] for i in range(len(nm))], float)
    d = pd.DataFrame(V, columns=cols)
    d.insert(0, "From ↓ to →", nm)
    cfg = {"From ↓ to →": st.column_config.TextColumn(disabled=True, pinned=True)} | {c: st.column_config.NumberColumn(min_value=lo, max_value=hi, step=step, width="small") for c in cols}
    r = sheet(o, n, label, d, (tuple(nm), tuple(cols), tag), help=help, cfg=cfg)
    M = r[list(cols)].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    return np.nan_to_num(M)


def clean(r, text, num, lo=None):
    """Rows with a name and numbers. Raises when nothing is left."""
    q = r.copy()
    for k in num:
        q[k] = pd.to_numeric(q[k], errors="coerce")
    q[text] = q[text].astype(object).where(q[text].notna(), "").astype(str).str.strip()
    q = q[(q[text] != "") & q[num].notna().all(axis=1)].reset_index(drop=True)
    if not len(q) or lo and len(q) < lo:
        raise ModelError(f"The table needs at least {lo or 1} complete rows.")
    return q
