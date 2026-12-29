"""Order of integration of the series, shown before the results of a model."""
import numpy as np
import pandas as pd
from engine import post as PE
from ui import plots as pl
from ui.report import cell, pval
from .common import star


def compute(names, D, x):
    return PE.orders(names, D, x.get("case", 3) >= 4)


def warn(R, z):
    """A note on the first tab when a series is not I(0) or I(1)."""
    two = [r["name"] for r in z.get("pre") or [] if r["order"] == 2]
    if two:
        R.note(f"{', '.join(two)}: the tests do not find stationarity even in first differences. The bounds tests are valid for I(0) and I(1) series only. See the tab \"Order of integration\".", "warning")


def tab(R, z, p, D, t, bounds=True):
    P = z["pre"]
    tr = z["x"].get("case", 3) >= 4
    f = lambda a, i: "" if not np.isfinite(a[0]) else cell(a[0], 3) + star(a[1])
    word = lambda r: "I(2) or higher?" if r["order"] == 2 else f"I({r['order']})" + ("" if r["sure"] else ", tests disagree")
    two = [r["name"] for r in P if r["order"] == 2]
    if bounds:
        R.note(f"{', '.join(two)}: no stationarity even in first differences, so the bounds tests do not apply. Difference or transform the series first." if two else "No series looks integrated of order two, so the bounds tests can be used.", "warning" if two else "success")
    d = pd.DataFrame([{"Series": r["name"], **{f"{n}, {w}": f(r[k][i], i) for k, w in (("lev", "levels"), ("dif", "changes")) for i, n in enumerate(("ADF", "PP", "KPSS"))}, "DF-GLS, levels": f(r["gls"][0], 0), "DF-GLS, changes": f(r["gls"][1], 0), "Order": word(r)} for r in P])
    n = pd.DataFrame([{"Series": r["name"], **{f"{n}, {w}{q}": r[k][i][j] for k, w in (("lev", "levels"), ("dif", "changes")) for i, n in enumerate(("ADF", "PP", "KPSS")) for j, q in enumerate(("", " p-value"))}, **{f"DF-GLS, {w}{q}": r["gls"][i][j] for i, w in enumerate(("levels", "changes")) for j, q in enumerate(("", " p-value"))}, "Order": r["order"]} for r in P])
    R.table(d, "Order of integration", f"Levels: constant{' and trend' if tr else ''}. Changes: constant. ADF lags by AIC. ADF and PP: the null is a unit root. KPSS: the null is stationarity. ***, **, *: the null is rejected at 1, 5 and 10%. The order follows the majority of ADF, PP and KPSS at 5%. DF-GLS (Elliott, Rothenberg and Stock 1996), lags by MAIC, has more power near a unit root in levels.", numbers=n)
    q = [r for r in P if np.isfinite(r["za"][0])]
    if q:
        R.table(pd.DataFrame([{"Series": r["name"], "Zivot-Andrews t": cell(r["za"][0], 3) + ("**" if r["za"][0] < r["za"][1] else ""), "5% critical value": r["za"][1], "Break": p.tlab(t[r["za"][2]]) if r["za"][2] is not None and r["za"][2] < len(t) else "",
                                       "Reading": "Stationary around a break" if r["za"][0] < r["za"][1] else "Unit root not rejected"} for r in q]), "Unit root with one break at an unknown date", f"Break in the level{' and the slope' if tr else ''}. **: rejected at 5%. The pages on unit roots offer many more tests.")
    x = p.time(t)
    N = [r["name"] for r in P]
    R.fig(pl.panels(x, list(np.asarray(D, float).T), N, zero=False), "Levels", data=pd.DataFrame({"Period": [p.tlab(a) for a in t], **dict(zip(N, np.asarray(D, float).T))}))
    R.fig(pl.panels(x[1:], list(np.diff(np.asarray(D, float), axis=0).T), ["Δ" + a for a in N]), "First differences")
