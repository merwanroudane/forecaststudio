"""Home, data and about pages."""
import os
import numpy as np
import pandas as pd
import streamlit as st
from ui import data as dt, dummy, plots as pl, transform
from ui.kit import P, header
from ui.report import DEV, GIT, MAIL, Report
from .page import EX, load_example

def page_home():
    from .registry import FAMILIES
    pg = st.session_state["pages"]
    n = sum(len(m) for *_, G in FAMILIES for _, m in G)
    st.html(f"""<div class='pv-hero'><div><h1>Forecast Studio</h1><p>From the first look at a series to the view of the long term: econometric models, machine learning, deep networks, hybrids, nowcasting and foresight, each with its tests before and after.</p>
    <div class='pv-by'>Developed by <b>{DEV}</b></div></div></div>""")
    c = st.columns([1, 1.2, .9])
    c[0].page_link(pg["data"], label="Start with your data", icon=":material/upload_file:")
    if "race" in pg:
        c[1].page_link(pg["race"], label="Compare many methods with one button", icon=":material/emoji_events:")
    c[2].page_link(pg["about"], label="Methods and references", icon=":material/menu_book:")
    st.html("""<div class='pv-steps'><div><b>1. Look</b><span>Trend, season, unusual values, breaks, memory, variance. What does this series ask for?</span></div>
    <div><b>2. Choose</b><span>Treat a problem or use a model that contains it. All options are set; change what you like.</span></div>
    <div><b>3. Forecast and test</b><span>One button gives the forecast, its intervals and a test on past dates against simple methods.</span></div>
    <div><b>4. Conclude</b><span>Combination, scenarios, foresight. Word, Excel, LaTeX and figures at print size.</span></div></div>""")
    st.markdown(f"#### {n} pages in {len(FAMILIES)} parts")
    for t, (_, _, _, d, G) in zip(st.tabs([f":material/{i}: {t}" for _, t, i, _, _ in FAMILIES], key="home_tabs"), FAMILIES):
        with t:
            st.caption(d)
            for g, ms in G:
                st.markdown(f"##### {g}")
                cs = st.columns(3)
                for i, (k, _, q, _, _, e) in enumerate(ms):
                    with cs[i % 3].container(border=True, key=f"card_{k}"):
                        st.page_link(pg[k], label=f"**{q}**")
                        st.caption(e)


@st.cache_data(show_spinner="Reading the file", max_entries=4)
def _read(name, raw, sheet, sep, dec):
    return dt.read(name, raw, sheet, sep, dec)


def _new(raw, name):
    s = st.session_state
    s["raw"], s["file"], s["ver"], s["derived"] = raw, name, s.get("ver", 0) + 1, []
    s["dummies"] = {}
    for k in [k for k in s if k.startswith("res_") or k in ("panel", "sample_sig", "example")]:
        del s[k]


TIMES = ["date", "year", "time", "quarter", "month", "period", "t", "annee", "année", "temps", "day", "week"]


@st.cache_data(show_spinner=False, max_entries=4)
def _time(raw):
    """Position of the time column among the columns, or None when no column identifies the rows."""
    best = None
    for k, c in enumerate(raw.columns):
        v = raw[c].dropna()
        if len(v) < .95 * len(raw) or v.duplicated().any():
            continue
        n = c.lower()
        s = 6 if n in TIMES else 4 if any(len(w) > 3 and w in n for w in TIMES) else 0
        if pd.api.types.is_datetime64_any_dtype(v):
            s += 8
        elif not pd.api.types.is_numeric_dtype(v):
            s = s + 5 if dt._dates(v).notna().mean() > .95 else 0
        elif bool((v == v.round()).all()) and v.is_monotonic_increasing:
            s += 3 if v.between(1700, 2200).all() else 1
        else:
            s = 0
        if s > 1 and (best is None or s > best[0]):
            best = s, k
    return None if best is None else best[1]


def page_data():
    s = st.session_state
    header("Data", "upload_file", "One row for each period and one column for each series, with a column for the date if there is one.")
    with st.container(border=True, key="opt_load"):
        c = st.columns([2.2, 1.2], vertical_alignment="center")
        up = c[0].file_uploader("Your file", dt.TYPES, key="up", help="Excel, CSV or text, Stata, SPSS, R, Parquet, JSON, OpenDocument.")
        de = c[1].selectbox("No data at hand? Take an example", list(EX), format_func=lambda k: EX[k]["title"], key="demo", persist_state=P)
        if c[1].button("Load the example", icon=":material/science:", width="stretch"):
            load_example(de)
            s["seen"] = up.file_id if up else None
        c[1].caption(EX[de]["say"])
        if up is not None:
            ext = up.name.rsplit(".", 1)[-1].lower()
            sheet, sep, dec = 0, None, None
            try:
                if ext in ("xlsx", "xls", "xlsm", "xlsb", "ods"):
                    sh = dt.sheets(up.getvalue())
                    sheet = st.selectbox("Sheet", sh, key="sheet") if len(sh) > 1 else sh[0]
                elif ext in ("csv", "txt", "tsv"):
                    a = st.columns(3)
                    sep = a[0].selectbox("Separator", [None, ",", ";", "\t", "|"], format_func=lambda v: {None: "Automatic", "\t": "Tab"}.get(v, v), key="sep")
                    dec = a[1].selectbox("Decimal mark", [None, ".", ","], format_func=lambda v: v or "Automatic", key="dec")
                tag = (up.file_id, sheet, sep, dec)
                if s.get("seen") not in (tag, up.file_id) or (s.get("seen") != tag and not s.get("example")):
                    _new(_read(up.name, up.getvalue(), sheet, sep, dec), up.name)
                    s["seen"] = tag
            except dt.DataError as e:
                st.error(str(e))
            except Exception as e:
                st.error(f"The file could not be opened. {type(e).__name__}: {e}")
    raw = s.get("raw")
    if raw is None:
        return
    cols, ver = list(raw.columns), s["ver"]
    with st.container(border=True, key="opt_struct"):
        st.markdown(f"**{s['file']}**: {len(raw):,} rows, {len(cols)} columns" + (f", and {len(s['derived'])} created" if s.get("derived") else ""))
        c = st.columns(2)
        g = _time(raw)
        tv = c[0].selectbox("Date or time", [None] + cols, 0 if g is None else g + 1, format_func=lambda v: "No date column: number the rows" if v is None else v, key=f"tv{ver}", persist_state=P)
        try:
            p = dt.Series(raw, tv)
        except dt.DataError as e:
            m = str(e)
            st.error("Some dates appear more than once. A panel has several rows for each date; keep one unit, or use one of the panel apps." if "repeat a unit-period" in m else m)
            st.dataframe(raw.head(20), width="stretch", hide_index=True)
            s.pop("panel", None)
            return
        except Exception as e:
            st.error(f"This column does not describe a time series. {type(e).__name__}: {e}")
            s.pop("panel", None)
            return
        if not p.vars:
            st.error("There is no numeric column besides the date.")
            s.pop("panel", None)
            return
        nm = {"M": "Monthly", "Q": "Quarterly", "Y": "Yearly", "W": "Weekly", "n": "Numbered periods", "rank": "Daily or irregular (periods without data are closed up)"}
        per = c[1].number_input("Periods in a year or cycle", 1, 366, p.per, key=f"per{ver}{tv}", persist_state=P, help="12 for months, 4 for quarters, 5 or 7 for days. Used by the seasonal tests and figures.")
        p.per = int(per)
        if s.get("dumcal") != (ver, tv):                    # dates are stored as positions on this calendar
            s["dummies"], s["dumcal"] = {}, (ver, tv)
            s["derived"] = [d for d in s["derived"] if d[2].get("b") is None]
        st.caption("Frequency found: " + nm[p.freq] + ".")
        with st.expander("Transform the series: logarithms, growth rates, normalization, standardization, arcsine, inverse hyperbolic sine, Box-Cox and more", icon=":material/transform:"):
            transform.replay(p)
            transform.maker(p, "data")
            st.caption("The page Transformations compares them with figures and tests.")
        dum = st.expander("Create dummy variables: single dates, level shifts, crises, seasons", icon=":material/toggle_on:")
        with st.expander("Choose the periods", icon=":material/filter_alt:"):
            a, b = p.sample
            if b > a:
                a, b = st.select_slider("Periods", list(range(a, b + 1)), (a, b), format_func=p.tlab, key=f"tr{ver}{tv}", persist_state=P)
        if (a, b) != p.sample:
            transform.replay(p, (a, b))                     # means and estimated powers use the chosen periods only
        p.restrict(a, b)
        if len(p.df) < 10:
            st.error("Fewer than ten periods are left. Widen the sample.")
            s.pop("panel", None)
            return
        nf, how = 0, None
        inside = [v for v in p.vars if p.df[v].notna().any() and p.df[v].loc[p.df[v].first_valid_index():p.df[v].last_valid_index()].isna().any()]
        if inside:
            how = st.selectbox("Missing values inside the series", [None] + list(dt.HOW), format_func=lambda v: "Leave the gaps: each test uses the longest stretch without gaps" if v is None else dt.HOW[v], key=f"fl{ver}", persist_state=P, help="The page Missing values compares the methods. Say in the article what you did.")
            if how:
                nf, p.how = p.fill(how), how
        with dum:
            if dummy.maker(p, "data"):
                st.caption("The models list these dummies among their regressors without a long-run effect.")
    s["panel"] = p
    s["sample_sig"] = (ver, tv, a, b, how, p.per, s.get("remade", 0))
    R = Report("data", "Data summary", {"File": s["file"], "Time": tv or "row number"})
    if nf:
        R.note(f"{nf} missing values were filled. Method: {dt.HOW[how].lower()}.")
    d = p.df[p.vars]
    R.cards({"Series": len(p.vars), "Periods": len(p.df), "First period": p.tlab(p.df._t.min()), "Last period": p.tlab(p.df._t.max()), "Frequency": nm[p.freq].split(" (")[0], "Missing values": int(d.isna().sum().sum())})
    t = st.tabs(["Descriptive statistics", "Figures", "Correlations", "Data"], key=f"tabs{ver}")
    with t[0]:
        R.table(pd.DataFrame({"Series": p.vars, "Obs.": d.count().to_numpy(), "Missing": d.isna().sum().to_numpy(), "Mean": d.mean().to_numpy(), "S.D.": d.std().to_numpy(), "Minimum": d.min().to_numpy(), "Median": d.median().to_numpy(), "Maximum": d.max().to_numpy(), "Skewness": d.skew().to_numpy(), "Kurtosis": (d.kurt() + 3).to_numpy()}), "Descriptive statistics", digits=3)
    with t[1]:
        v = st.multiselect("Series to draw", p.vars, p.vars[:9], key=f"pv{ver}", persist_state=P)
        if v:
            x = p.time(p.df._t)
            R.fig(pl.panels(x, [p.df[k] for k in v], v, zero=False), "Series over time")
    with t[2]:
        if len(p.vars) > 1:
            R.fig(pl.heat(d.corr().to_numpy(), p.vars, p.vars, "Correlation", -1, 1), "Correlations of the levels", "Trending series correlate even when nothing links them.")
    with t[3]:
        q = p.df.drop(columns=["_id", "_t"]).copy()
        q.insert(0, p.tv, [p.tlab(i) for i in p.df._t])
        st.dataframe(q, hide_index=True, width="stretch", height=420)
        transform.save(p, "tab")
    R.export()
    st.page_link(s["pages"]["explore"], label="Next: explore the series", icon=":material/arrow_forward:")


def page_about():
    from engine.fc import METHODS
    from .frame import FAMN
    from .registry import FAMILIES
    header("Methods and references", "menu_book", "How to choose, what each part computes, and what to cite.")
    st.html(f"""<div class='pv-dev'><div class='pv-ini'>MR</div><div><h3>{DEV}</h3><p>Developer of the app. Each page names the commands it corresponds to in other programs.</p>
    <p><a href='mailto:{MAIL}'>{MAIL}</a> · <a href='{GIT}' target='_blank'>github.com/merwanroudane</a></p></div></div>""")
    a, b, c, k, d = st.tabs(["How to choose", "How the test works", "All methods", "Comparisons with other programs", "References on evaluation"])
    a.markdown("""
| Your series | Start with | Then compare with |
|---|---|---|
| Fewer than 30 periods | Naive, drift, exponential smoothing, theta | Growth curves, grey models, Bayesian VAR with companions |
| A clear season | ETS, seasonal ARIMA, theta after seasonal indices | TBATS, structural model, Prophet, learners with season indicators |
| Several seasons (hours, days) | TBATS, dynamic harmonic regression | Boosting with calendar predictors, N-HiTS, foundation models |
| A trend that flattens | Damped trend | Growth curves, local trend of the structural model |
| Unusual values | The page Outliers | Score-driven t model, robust regression on lags, median losses |
| Breaks | Moving window, changing coefficients | Markov switching, model averaging, combination over windows |
| Volatility that comes in waves | GARCH family | Stochastic volatility, HAR with realised variance, GARCH with networks |
| Asymmetric cycles | SETAR, STAR | Markov switching, trees, recurrent networks |
| Many zeros | Croston, TSB | Count models, boosting with a count loss |
| Useful predictors | ARIMA with predictors, distributed lags | Lasso, factors, forests, networks |
| Related series | VAR, error correction | Bayesian VAR, factor models, VAR with networks |
| Indicators published earlier than the target | Bridge equations, MIDAS | Factor model with missing values, mixed-frequency VAR |
| No idea | The page that compares many methods | A combination of the best few |

**Two ways with a problem of the series.** Either treat it (remove the season, correct an outlier) and use a plain model, or leave the series as it is and use a model that contains the feature. The part Problems and solutions compares both in the test period. Do not do both at once: a season removed and then modelled again does harm.

**Simple methods first.** Every page compares its method with simple ones on past dates. A complicated model that does not beat them should not be used, whatever its fit.
""")
    b.markdown("""
- **Forecast dates.** The method goes back to several past dates, uses only what was known then, estimates again and forecasts. The errors of those dates are the honest measure of accuracy. Transformations, seasonal indices, scaling and the choice of settings are repeated inside each date.
- **Horizon.** Every date gives forecasts from one period to the whole horizon. The tables show the criteria for all horizons together and for each one.
- **Scaled errors.** MASE and RMSSE divide by the naive error inside the sample, so that series in different units can be compared. A value below 1 beats the naive method.
- **Intervals.** They come from the model when it has a distribution. Otherwise they come from the errors of the test period, horizon by horizon (conformal prediction). The test compares the promised coverage with what happened.
- **Tests.** Diebold and Mariano with the correction for small samples, Giacomini and White, encompassing, the model confidence set, and tests of bias, direction and the whole distribution.
- **Future predictors.** A model with predictors needs their future values. Known values are taken from the file; otherwise they are forecast. In the test period the app does the same as in the real forecast, which avoids results that are too good.
- **Settings chosen by a search.** The search uses the last blocks before the first forecast date, never the test period.
""")
    rows = [{"Family": FAMN.get(m.fam, m.fam), "Method": m.name, "Reference": m.ref, "Also in": m.pk} for m in METHODS.values()]
    c.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=620)
    c.caption(f"{len(rows)} methods on {sum(len(m) for *_, G in FAMILIES for _, m in G)} pages.")
    f = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "checks.csv")
    k.dataframe(pd.read_csv(f).fillna("").rename(columns={"page": "Page", "method": "Method", "compared_with": "Compared with", "result": "Result", "remark": "Remark"}), width="stretch", hide_index=True, height=620)
    k.caption("The same data in both programs. Networks and other methods that start from random numbers have no exact counterpart; they are measured by their errors on past dates.")
    d.markdown("\n".join(f"- {t} [{q}](https://doi.org/{q})" if q else f"- {t}" for t, q in REFS))


REFS = [("Hyndman and Athanasopoulos (2021). Forecasting: principles and practice, 3rd edition. OTexts. https://otexts.com/fpp3", ""),
        ("Petropoulos et al. (2022). Forecasting: theory and practice. International Journal of Forecasting.", "10.1016/j.ijforecast.2021.11.001"),
        ("Makridakis, Spiliotis and Assimakopoulos (2020). The M4 competition. International Journal of Forecasting.", "10.1016/j.ijforecast.2019.04.014"),
        ("Makridakis, Spiliotis and Assimakopoulos (2022). M5 accuracy competition. International Journal of Forecasting.", "10.1016/j.ijforecast.2021.11.013"),
        ("Hyndman and Koehler (2006). Another look at measures of forecast accuracy. International Journal of Forecasting.", "10.1016/j.ijforecast.2006.03.001"),
        ("Diebold and Mariano (1995). Comparing predictive accuracy. Journal of Business & Economic Statistics.", "10.1080/07350015.1995.10524599"),
        ("Harvey, Leybourne and Newbold (1997). Testing the equality of prediction mean squared errors. International Journal of Forecasting.", "10.1016/S0169-2070(96)00719-4"),
        ("Giacomini and White (2006). Tests of conditional predictive ability. Econometrica.", "10.1111/j.1468-0262.2006.00718.x"),
        ("Hansen, Lunde and Nason (2011). The model confidence set. Econometrica.", "10.3982/ECTA5771"),
        ("Gneiting and Raftery (2007). Strictly proper scoring rules, prediction, and estimation. Journal of the American Statistical Association.", "10.1198/016214506000001437"),
        ("Berkowitz (2001). Testing density forecasts. Journal of Business & Economic Statistics.", "10.1198/07350010152596718"),
        ("Pesaran and Timmermann (1992). A simple nonparametric test of predictive performance. Journal of Business & Economic Statistics.", "10.1080/07350015.1992.10509922")]
