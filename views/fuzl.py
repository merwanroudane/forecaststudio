"""Before a fuzzy model: what the sets should describe, intervals, number of sets, order, stability, and all fuzzy methods side by side.

Developed by Dr Merwan Roudane (merwanroudane920@gmail.com, https://github.com/merwanroudane).
"""
import numpy as np
import pandas as pd
import streamlit as st
from engine import fuzzy as fz, fuzzy2 as f2
from engine.arima import ndiffs, nsdiffs
from engine.base import ModelError
from engine.fc import METHODS, Data
from ui import cp, fp, plots as pl
from .frame import Box, before, data_opts
from .page import EX, T, page
from .types_ import crit

RL = {"chen": "Chen", "yu": "Yu", "freq": "Efendi and Ismail", "trend": "Cheng", "hu": "Huarng", "singh": "Singh", "pw": "Probabilistic"}
SET = {"fast": "Fuzzy time series and fuzzy regression", "all": "All, with neuro-fuzzy learners", "no": "None"}


def _o(o, x):
    a = data_opts(o, x, "sales", 0, False, None, None)
    c = st.columns(4)
    a["var"] = o.sel(c[0], "var", "What the sets describe", {"auto": "Chosen by tests"} | {k: v for k, v in fz.VAR.items() if k != "auto"})
    a["k"] = o.int(c[1], "k", "Fuzzy sets for the comparison of intervals", 0, 0, 60, "0: a number suited to the sample")
    a["mf"] = o.sel(c[2], "mf", "Shape of the sets", fz.MF)
    a["share"] = o.int(c[3], "share", "Last part of the sample for errors, %", 25, 10, 50)
    c = st.columns(4)
    a["set"] = o.sel(c[0], "set", "Fuzzy methods to compare", SET)
    a["dates"] = o.int(c[1], "dates", "Dates of the comparison", 6, 2, 40)
    a["seed"] = o.int(c[2], "seed", "Seed", 1, 1, 10 ** 6)
    return a


def _mi(a, b):
    """Mutual information of two sequences of labels, in bits."""
    N = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(N, (a, b), 1)
    P = N / N.sum()
    E = P.sum(1, keepdims=True) * P.sum(0, keepdims=True)
    g = P > 0
    return float((P[g] * np.log2(P[g] / E[g])).sum())


def fuzzyen(z, m=2, r=.2, n=2):
    """Fuzzy entropy (Chen, Wang, Xie and Yu 2007)."""
    z = (z - z.mean()) / (z.std() or 1)
    z = z[-1500:]

    def phi(k):
        A = np.lib.stride_tricks.sliding_window_view(z, k)[:len(z) - m]
        A = A - A.mean(1, keepdims=True)
        s = 0.
        for i in range(len(A)):
            d = np.abs(A - A[i]).max(1)
            s += np.exp(-(d / r) ** n).sum() - 1
        return s / (len(A) * (len(A) - 1))
    a, b = phi(m), phi(m + 1)
    return float(np.log(a / b)) if a > 0 and b > 0 else np.nan


def _calc(out, x, a, cb):
    b = Box(x, a, 20)
    y, s, H = b.y, b.s, b.H
    n = len(y)
    if n < 20:
        raise ModelError("These checks need at least 20 periods.")
    w = fz.Work(y, a["var"], s)
    z = w.z
    c = len(z) - max(6, len(z) * a["share"] // 100)
    lt = b.tm[len(b.tm) - len(z):]
    r = np.random.default_rng(a["seed"])
    S0 = fz.Sets(fz.edges(z, "grid", a["k"], a["seed"]), a["mf"])
    lab = S0.lab(z)

    # ---------------------------------------------------------------- the variable
    out.tab("What to describe")
    dn, sn = ndiffs(y)[0], (nsdiffs(y, s)[0] if s > 1 and n > 4 * s else 0)
    rows = []
    for h in ("lev", "dif", "pct", "sdif"):
        if h == "pct" and (y <= 0).any() or h == "sdif" and (s < 2 or n < 4 * s):
            continue
        v = fz.Work(y, h, s)
        S_ = fz.Sets(fz.edges(v.z, "grid", a["k"], 1), a["mf"])
        q = len(v.z) * (100 - a["share"]) // 100
        S1 = fz.Sets(fz.edges(v.z[:q], "grid", a["k"], 1), a["mf"])
        M = fz.Groups(S1, {"fire": "hard"}, "freq")
        M.learn(v.z[:q])
        f = v.fit(fz.one(M, v.z))
        e = (y - f)[v.off + q:]
        i = S1.lab(v.z)
        rows.append({"The sets describe": fz.VAR[h], "Unit root left": "yes" if ndiffs(v.z)[0] else "no", "Last part outside the range seen before, %": 100 * np.mean((v.z[q:] < v.z[:q].min()) | (v.z[q:] > v.z[:q].max())), "Sets visited only in the last part": len(set(i[q:]) - set(i[:q])), "Fuzzy entropy": fuzzyen(v.z), "One-step RMSE in the last part": float(np.sqrt(np.mean(e ** 2)))})
        cb(.02 * len(rows))
    V = pd.DataFrame(rows)
    best = V.loc[V["One-step RMSE in the last part"].idxmin(), "The sets describe"]
    out.cards({"Periods": n, "Differences needed": dn, "Seasonal differences needed": sn, "Chosen": fz.WN[w.how].capitalize()})
    out.table(V, "Level, changes or seasonal changes", "Errors are on the scale of the series, with the rules of Efendi and Ismail. Rules between levels cannot say anything about values outside the past range. Low fuzzy entropy: a regular series.")
    (out.note if dn and w.how == "lev" else out.good)("The series has a unit root and the sets describe its level: forecasts cannot leave the past range." if dn and w.how == "lev" else f"Smallest error in the last part: {best[0].lower() + best[1:]}.")
    out.fig(lambda: cp.groups(lt, {fz.WN[w.how].capitalize(): z, "Middle of the set": S0.c[lab]}, fz.WN[w.how].capitalize(), markers=False), "The series in fuzzy terms")
    before(out, b)

    # ---------------------------------------------------------------- intervals
    out.tab("Intervals")
    P, R, L_ = [], {}, {}
    for h in fz.PART:
        try:
            S_ = fz.Sets(fz.edges(z[:c], h, a["k"], a["seed"]), a["mf"])
            F_ = fz.Sets(fz.edges(z, h, a["k"], a["seed"]), a["mf"])
        except (ModelError, ValueError):
            continue
        E = {}
        for q in RL:
            try:
                M = f2.rule(q, S_, {"wt": "fr"})
                M.learn(z[:c])
                E[RL[q]] = float(np.sqrt(np.mean((z[c:] - fz.one(M, z)[c:]) ** 2)))
            except (ModelError, ValueError):
                E[RL[q]] = np.nan
        i = F_.lab(z)
        p = np.bincount(i, minlength=F_.k) / len(z)
        g = p[p > 0]
        R[fz.PART[h]] = E
        L_[fz.PART[h]] = F_
        P.append({"Intervals": fz.PART[h], "Sets": F_.k, "Shortest": F_.w.min(), "Longest": F_.w.max(), "Never visited": int((p == 0).sum()), "Fewest cases in a visited set": int(len(z) * g.min()), "Evenness, 0 to 1": float(-(g * np.log(g)).sum() / np.log(F_.k)), "Rounding error": float(np.sqrt(np.mean((z - F_.c[i]) ** 2))), "Mean error of all rules": float(np.nanmean(list(E.values())))})
        cb(.1 + .02 * len(P))
    P = pd.DataFrame(P).sort_values("Mean error of all rules")
    out.table(P, "Ways to divide the range", f"One-step errors on the last {a['share']}% of the sample; the rules and the intervals saw only the rest. Rounding error: what is lost when each value becomes the middle of its set.")
    Z = pd.DataFrame(R).T.loc[P["Intervals"]]
    out.fig(lambda: pl.heat(Z.to_numpy(), list(Z.columns), list(Z.index), "RMSE", fmt=".3g"), "Error by intervals and rules")
    sp = float(np.nanmax(Z.to_numpy()) / np.nanmin(Z.to_numpy()) - 1)
    ro, co = np.unravel_index(np.nanargmin(Z.to_numpy()), Z.shape)
    out.good(f"Best pair: {Z.index[ro].lower()} with the rules of {Z.columns[co]}. The worst pair has an error {100 * sp:.0f}% larger, so the choice of the intervals {'matters much' if sp > .25 else 'matters little'} here.")
    nb = P["Intervals"].iloc[0]

    def _iv():
        import plotly.graph_objects as go
        from ui.colors import CAT
        f = go.Figure()
        for j, h in enumerate(P["Intervals"][::-1]):
            for e in L_[h].e:
                f.add_trace(go.Scatter(x=[e, e], y=[j - .38, j + .38], mode="lines", line=dict(color=CAT[j % len(CAT)], width=2), showlegend=False, hoverinfo="x"))
        f.add_trace(go.Scatter(x=z, y=np.full(len(z), -1.) + r.uniform(-.25, .25, len(z)), mode="markers", marker=dict(size=4, color=CAT[0], opacity=.45), name="Values", showlegend=False))
        f.update_yaxes(tickvals=list(range(-1, len(P))), ticktext=["Values"] + list(P["Intervals"][::-1]))
        f.update_xaxes(title=fz.WN[w.how].capitalize())
        return pl.finish(f, 90 + 34 * len(P))
    out.fig(_iv, "Borders of the intervals")
    g = np.linspace(L_[nb].e[0], L_[nb].e[-1], 400)
    M = L_[nb].mu(g)
    out.fig(lambda: cp.groups(g, {f"A{i + 1}": M[:, i] for i in range(M.shape[1])}, "Membership", fz.WN[w.how].capitalize(), markers=False), f"Fuzzy sets with the best intervals: {nb.lower()}")

    # ---------------------------------------------------------------- number of sets
    out.tab("Number of sets")
    K = [k for k in (3, 4, 5, 6, 7, 8, 9, 10, 12, 14, 17, 20, 25, 30, 40) if k <= max(5, c // 3)]
    D, t = {RL[q]: [] for q in ("chen", "yu", "freq", "hu", "pw")}, []
    for k in K:
        S_ = fz.Sets(fz.edges(z[:c], "grid", k), a["mf"])
        for q in ("chen", "yu", "freq", "hu", "pw"):
            M = f2.rule(q, S_, {"wt": "fr"})
            M.learn(z[:c])
            D[RL[q]].append(float(np.sqrt(np.mean((z[c:] - fz.one(M, z)[c:]) ** 2))))
        i = S_.lab(z)
        st_ = set(i[:c - 1])
        t.append({"Sets": k, "Cases per set": c / k, "Rules without cases in the last part, %": 100 * np.mean([q not in st_ for q in i[c - 1:-1]]), "Rounding error": float(np.sqrt(np.mean((z - S_.c[i]) ** 2)))} | {n_: v[-1] for n_, v in D.items()})
        cb(.35 + .01 * len(t))
    Kt = pd.DataFrame(t)
    out.table(Kt, "From few to many sets", "Few sets: coarse forecasts. Many sets: rules with no or one case.")
    out.fig(lambda: cp.groups(np.array(K, float), {k: np.array(v) for k, v in D.items()}, "One-step RMSE", "Fuzzy sets"), "Error by number of sets")
    kb = {n_: K[int(np.argmin(v))] for n_, v in D.items()}
    kk = int(np.median(list(kb.values())))
    C = []
    for k in range(2, min(12, len(z) // 6)):
        cc, U = fz.fcm(z, k)
        C.append((k,) + fz.validity(z, cc, U))
    C = pd.DataFrame(C, columns=["Clusters", "Partition coefficient", "Partition entropy", "Xie and Beni"])
    out.table(C, "Validity of fuzzy clusters", "For fuzzy c-means. Best: a large partition coefficient, a small entropy, a small Xie and Beni value.")
    out.fig(lambda: cp.small([(q, {q: (C["Clusters"].to_numpy(float), C[q].to_numpy())}, None) for q in C.columns[1:]], "Clusters", "", nc=3, legend=False), "Validity by number of clusters")
    out.good("Best number of sets by rule: " + ", ".join(f"{k} {v}" for k, v in kb.items()) + f". Middle of these: {kk}.")

    # ---------------------------------------------------------------- order and memory
    out.tab("Order and memory")
    S_ = fz.Sets(fz.edges(z, "freq", min(max(3, int(len(z) ** .34)), 7)), a["mf"])
    l = S_.lab(z)
    te = fz._tests(l, S_.k)
    out.tests([T(*v) for v in te], "Tests on the sequence of sets", f"With {S_.k} sets that hold equally many cases, so that no set is empty.")
    m = min(max(2 * s, 12), len(z) // 4, 48)
    I_, U_ = [], []
    for h in range(1, m + 1):
        I_.append(_mi(l[:-h], l[h:]))
        U_.append(np.quantile([_mi(r.permutation(l[:-h]), l[h:]) for _ in range(60)], .95))
    I_, U_ = np.array(I_), np.array(U_)
    out.fig(lambda: cp.groups(np.arange(1., m + 1), {"Shared information": I_, "95% limit without memory": U_}, "Bits", "Lag", dash={"95% limit without memory": "dash"}), "What a past set tells about the present one", "Mutual information of the sets. It also sees relations that are not linear.")
    cb(.55)
    rows = []
    for p in range(1, 7):
        if len(z) < 12 * p:
            break
        G = [tuple(q) for q in np.lib.stride_tricks.sliding_window_view(l, p)[:-1]]
        q0 = c - p
        sn_ = set(G[:q0])
        M = fz.High(S_, {"p": p, "wt": "fr"})
        M.learn(z[:c])
        cnt = pd.Series(G).value_counts()
        rows.append({"Order": p, "Different patterns": len(cnt), "Seen only once, %": 100 * float((cnt == 1).mean()), "Patterns of the last part seen before, %": 100 * np.mean([q in sn_ for q in G[q0:]]), "One-step RMSE in the last part": float(np.sqrt(np.mean((z[c:] - fz.one(M, z)[c:]) ** 2)))})
    O = pd.DataFrame(rows)
    out.table(O, "Order of the relations", "A pattern that was never seen falls back to a shorter one.")
    pb = int(O.loc[O["One-step RMSE in the last part"].idxmin(), "Order"])
    out.fig(lambda: cp.small([("Error", {"RMSE": (O["Order"].to_numpy(float), O.iloc[:, 4].to_numpy())}, None), ("Patterns seen before, %", {"Seen": (O["Order"].to_numpy(float), O.iloc[:, 3].to_numpy())}, None)], "Order", "", nc=2, legend=False, zero=False), "Error and coverage by order")
    if s > 1:
        q = np.arange(len(l)) % s
        v = _mi(q, l)
        u = [_mi(r.permutation(q), l) for _ in range(199)]
        out.tests([T("The season tells nothing about the set", "Season and set are independent", v, "Permutations, 199", (1 + np.sum(np.array(u) >= v)) / 200, "Season is left: use seasonal rules or seasonal changes", "No season left")], "Season in the sets", f"For the {fz.WN[w.how]}. Statistic: mutual information in bits.")
    N = np.zeros((S_.k, S_.k))
    np.add.at(N, (l[:-1], l[1:]), 1)
    out.fig(lambda: pl.heat(N / np.maximum(N.sum(1, keepdims=True), 1), S_.names, [f"{q}: {S_.e[i]:.4g} to {S_.e[i + 1]:.4g}" for i, q in enumerate(S_.names)], "Share", xtitle="Next period"), "Moves between the sets", "Share of the moves from the set in the row to the set in the column.")

    # ---------------------------------------------------------------- change
    out.tab("Do the relations last?")
    ww = max(12, min(len(z) // 4, 60))
    e1, e2 = np.full(len(z), np.nan), np.full(len(z), np.nan)
    for i in range(ww, len(z)):
        j = l[i - 1]
        A, B_ = np.flatnonzero(l[:i - 1] == j) + 1, np.flatnonzero(l[i - ww:i - 1] == j) + i - ww + 1
        e1[i] = z[i] - (S_.c[l[A]].mean() if len(A) else S_.c[j])
        e2[i] = z[i] - (S_.c[l[B_]].mean() if len(B_) else S_.c[j])
    ro_ = lambda e: np.sqrt(pd.Series(e ** 2).rolling(ww, min_periods=ww // 2).mean().to_numpy())
    r1, r2 = np.sqrt(np.nanmean(e1 ** 2)), np.sqrt(np.nanmean(e2 ** 2))
    out.table(pd.DataFrame({"Rules learned from": ["All the past", f"The last {ww} periods"], "One-step RMSE": [r1, r2]}), "Fixed or time-variant rules")
    out.fig(lambda: cp.groups(lt, {"All the past": ro_(e1), f"Last {ww} periods": ro_(e2)}, "RMSE of the last periods", markers=False), "Error of both over time")
    chg = te[-1][4] < .05 if len(te) > 2 else False
    out.note(("The relations differ between both halves. " if chg else "No difference between both halves was shown. ") + (f"Rules of the last {ww} periods have the smaller error: try the time-variant or the nonstationary method." if r2 < r1 else "Rules from all the past have the smaller error: a time-invariant method is enough."), "warning" if chg else "info")
    cb(.65)

    # ---------------------------------------------------------------- all methods
    names = []
    if a["set"] != "no":
        out.tab("Fuzzy methods compared")
        H1 = min(H, max(1, n // 6))
        E = np.unique(np.linspace(min(max(n * 2 // 3, 16), n - H1), n - H1, a["dates"]).astype(int))
        A = np.array([y[e:e + H1] for e in E])
        ks = [k for k, m_ in METHODS.items() if m_.fam == "fuz" and m_.x < 2 and k not in ("ftann", "ftopt") and (s > 1 or k != "ftseas") and (a["set"] == "all" or k.startswith("ft") or k in ("fzreg", "fzarima"))]
        F, fail = {}, []
        for i, k in enumerate(["theta", "autoarima"] + ks):
            m_, stt, f = METHODS[k], None, []
            try:
                for e in E:
                    d = Data(s, seed=a["seed"], state=stt, show=False)
                    q = m_(y[:e], H1, d, sim=300) if any(p.n == "sim" for p in m_.opts) else m_(y[:e], H1, d)
                    stt = q.state or stt
                    f.append(q.mean)
                F[m_.name + (" (benchmark)" if i < 2 else "")] = np.array(f)
                names.append((k, float(np.sqrt(np.mean((np.array(f) - A) ** 2)))))
            except (ModelError, ValueError, np.linalg.LinAlgError, FloatingPointError):
                fail.append(m_.name)
            cb(.65 + .34 * (i + 1) / (len(ks) + 2))
        if s > 1:
            F["Seasonal naive (benchmark)"] = np.array([[y[e - s + h % s] for h in range(H1)] for e in E])
        F["Naive (benchmark)"] = np.array([np.repeat(y[e - 1], H1) for e in E])
        crit(out, b, E, A, F, a, "All fuzzy methods with their standard settings", f"{len(E)} dates, {H1} periods ahead each, all learned only from the past of each date. Few dates: small differences mean little.")
        if fail:
            out.note("Not possible with this sample: " + ", ".join(fail) + ".")
        bm = min(v for k, v in names if k in ("theta", "autoarima"))
        fb = sorted([(v, k) for k, v in names if k not in ("theta", "autoarima")])
        if fb:
            q = 100 * (fb[0][0] / bm - 1)
            (out.good if q < 0 else out.note)(f"Best fuzzy method: {METHODS[fb[0][1]].name}. Its error is {abs(q):.1f}% {'below' if q < 0 else 'above'} that of the better of Theta and ARIMA." + (" It was the best of many, so expect less from it in the future." if q < 0 else ""))
            out.links([k for _, k in fb[:6]], "Pages of the best fuzzy methods")

    # ---------------------------------------------------------------- advice
    out.head().cards({"Describe": fz.WN[w.how], "Intervals": nb, "Fuzzy sets": kk, "Order": pb, "Relations": "changing" if chg else "stable", "Memory of the sets": "yes" if te[0][4] < .05 else "not shown"})
    tips = [f"let the sets describe {best[0].lower() + best[1:]}", f"start with {kk} sets and {nb[0].lower() + nb[1:]}", f"use order {pb}"]
    if chg and r2 < r1:
        tips.append("use a time-variant or nonstationary method")
    out.good("What these checks suggest: " + "; ".join(tips) + ".")
    if te[0][4] >= .05:
        out.note("The next set does not depend visibly on the present one. Rules between sets can hardly beat a mean here.", "warning")


page("ftlab", "Checks before a fuzzy model", "science", "What to describe, 12 kinds of intervals, number of sets, order, stability, all methods compared", "Answers the questions that every fuzzy time series model asks: level or changes, which intervals, how many sets, which order, fixed or changing rules. Then compares the fuzzy methods.", "Song and Chissom (1993); Huarng (2001); Huarng and Yu (2006); Bezdek (1981); Xie and Beni (1991); Bose and Mali (2019)", "pyFTS (partitioners, benchmarks); AnalyzeTS (fuzzy.ts1)", "sales", _o, _calc, "Run the checks", also=tuple(EX))
