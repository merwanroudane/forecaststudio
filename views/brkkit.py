"""The equation shared by the breaks and threshold pages: dependent variable, lags, regressors, fixed terms, which coefficients may change."""
import numpy as np
import pandas as pd
import streamlit as st
from engine import tse
from engine.base import ModelError
from .regkit import data, fixed, yx


def equation(o, p, nx=1, how="lev", need=0, py=0, mx=8, det="c", dets=("c", "ct", "ctt", "n"), used=()):
    """Widgets. The lags of the dependent variable and of the regressors sit in one row."""
    y, xs = yx(o, p, nx, how, mx, need)
    c = st.columns([1.2, 1.4, 3])
    o.int(c[0], "py", "Lags of the dependent variable", py, 0, 24)
    o.text(c[1], "qx", "Lags of the regressors", "0", help="One number for all, or one for each regressor in order: 0, 2, 1. A 2 keeps the current value and adds two lags.")
    return y, xs, c[2]


def qlags(x, k):
    try:
        q = [int(float(a)) for a in str(x.get("qx", "0")).replace(",", " ").replace(";", " ").split()]
    except ValueError:
        raise ModelError("Lags of the regressors: type whole numbers.") from None
    q = q * k if len(q) == 1 else q
    if len(q) != k or (q and (min(q) < 0 or max(q) > 24)):
        raise ModelError(f"Lags of the regressors: type one number, or {k} numbers between 0 and 24.")
    return q


def build(p, x, extra=(), how=None, mn=20, lead=0):
    """Dictionary with y, Z (constant first, then the lags of y, the regressors and the other fixed terms), names, time codes, positions of each group. extra: series that are needed but are not regressors. lead: periods lost at the start."""
    ex = [v for v in dict.fromkeys(extra) if v and v != x["y"] and v not in x["x"]]
    k = len(x["x"])
    h = how if how is not None else x.get("how", "lev")
    D, t, N, F, Fn = data(p, x, [x["y"]] + list(x["x"]) + ex, mn=mn, how=[h] * (1 + k) + [x.get("howq", h)] * len(ex))
    q = qlags(x, k)
    Z, nm, g = tse.design(D[:, 0], D[:, 1:1 + k], N[0], N[1:1 + k], x["py"], q, F, Fn)
    c = [i for i, n in enumerate(nm) if n == "Constant"]
    fx = [i for i in g["fix"] if i not in c]
    main = [i for i in range(len(nm)) if i not in c + fx]
    o = c + main + fx
    Z, nm = Z[:, o], [nm[i] for i in o]
    if not nm:
        raise ModelError("The equation is empty. Choose a regressor, a constant or a lag.")
    ok = np.isfinite(Z).all(1)
    ok[:lead] = False
    at = np.flatnonzero(ok)
    if len(at) < len(nm) + 10:
        raise ModelError(f"Only {len(at)} periods remain for {len(nm)} coefficients.")
    own = {o.index(i): j for j, i in enumerate(g["y"], 1)}
    z = dict(D=D, t=t, N=N, at=at, y=D[at, 0], Z=Z[at], nm=nm, tm=t[at], own=own, con=bool(c), kc=len(c), km=len(main), g={a: [o.index(i) for i in b] for a, b in g.items() if a != "xzlag"},
             S={v: D[:, 1 + k + i] for i, v in enumerate(ex)} | {x["y"]: D[:, 0]} | {v: D[:, 1 + i] for i, v in enumerate(x["x"])}, SN=dict(zip([x["y"]] + list(x["x"]) + ex, N)))
    z["cat"] = {"Constant": c and [0] or [], "Lags of the dependent variable": list(own), "Other terms": list(range(len(c) + len(main), len(nm)))} | {v: z["g"].get(N[1 + i], []) for i, v in enumerate(x["x"])}
    return z


def changing(o, c, x, xs, label="Coefficients that change", trend=True):
    """Which coefficients may differ between regimes."""
    a = ["Constant", "Lags of the dependent variable"] + xs + (["Other terms"] if trend else [])
    return o.multi(c, "chg", label, a, ["Constant", "Lags of the dependent variable"] + xs, help="The other coefficients keep one value for the whole sample. “Other terms” are the trend, the seasons, the dummies and the other regressors.")


def split(z, chg):
    """Columns that change and columns that do not."""
    a = sorted({i for v in chg for i in z["cat"].get(v, [])})
    if not a:
        raise ModelError("Choose at least one coefficient that may change.")
    b = [i for i in range(len(z["nm"])) if i not in a]
    return a, b


def codes(p, z, b):
    """Time codes of the last period of each regime."""
    return [int(z["tm"][int(i) - 1]) for i in b]


def spans(p, z, b):
    g = [0] + [int(i) for i in b] + [len(z["y"])]
    return [f"{p.tlab(z['tm'][a])} to {p.tlab(z['tm'][c - 1])}" for a, c in zip(g[:-1], g[1:])]


def num(x, label, n=1):
    try:
        v = [float(a) for a in str(x).replace(",", " ").replace(";", " ").split()]
    except ValueError:
        raise ModelError(f"{label}: type numbers.") from None
    if n and len(v) != n:
        raise ModelError(f"{label}: type {n} number{'s' if n > 1 else ''}.")
    return v
