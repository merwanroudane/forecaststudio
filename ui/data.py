"""Reading files, the calendar and derived variables."""
import io
import re
import numpy as np
import pandas as pd
from engine import transf
from engine.base import ModelError

TYPES = ["csv", "txt", "tsv", "xlsx", "xls", "xlsm", "xlsb", "ods", "dta", "sav", "parquet", "json", "rds", "rdata"]


class DataError(Exception):
    pass


def sheets(raw):
    return pd.ExcelFile(io.BytesIO(raw)).sheet_names


def _csv(raw, sep, dec):
    for enc in ("utf-8-sig", "cp1256", "latin-1"):
        try:
            txt = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if sep is None:
        head = txt[:20000].splitlines()[:20]
        sep = max([";", "\t", "|", ","], key=lambda s: (min([l.count(s) for l in head if l.strip()] or [0]), s == ","))
    if dec is None:
        dec = "," if sep != "," and re.search(r"\d,\d", txt[:20000]) and not re.search(r"\d\.\d", txt[:20000]) else "."
    return pd.read_csv(io.StringIO(txt), sep=sep, decimal=dec)


def read(name, raw, sheet=0, sep=None, dec=None):
    ext = name.rsplit(".", 1)[-1].lower()
    b = io.BytesIO(raw)
    try:
        if ext in ("csv", "txt", "tsv"):
            d = _csv(raw, sep, dec)
        elif ext in ("xlsx", "xls", "xlsm", "xlsb", "ods"):
            d = pd.read_excel(b, sheet_name=sheet)
        elif ext == "dta":
            try:
                d = pd.read_stata(b)
            except ValueError:      # repeated value labels
                d = pd.read_stata(io.BytesIO(raw), convert_categoricals=False)
        elif ext == "parquet":
            d = pd.read_parquet(b)
        elif ext == "json":
            d = pd.read_json(b)
        else:
            import os, tempfile
            f = tempfile.NamedTemporaryFile(delete=False, suffix="." + ext)
            try:
                f.write(raw)
                f.close()
                if ext == "sav":
                    d = pd.read_spss(f.name)
                else:
                    import pyreadr
                    d = next(iter(pyreadr.read_r(f.name).values()))
            finally:
                os.unlink(f.name)
    except ImportError as e:
        raise DataError(f"Reading .{ext} files needs the Python package '{e.name}'. Install it, or save the file as Excel or CSV.")
    except Exception as e:
        raise DataError(f"The file could not be read as .{ext}: {e}")
    d.columns = [str(c).strip() for c in d.columns]
    d = d.loc[:, ~d.columns.duplicated()].dropna(how="all")
    for c in d.columns:             # numbers stored as text
        if d[c].dtype == object or pd.api.types.is_string_dtype(d[c]):
            s = d[c].astype(str).str.strip().replace({"": None, "..": None, "NA": None, "N/A": None, "nan": None, "None": None, "<NA>": None, ".": None})
            x = pd.to_numeric(s.str.replace(r"(?<=\d)[ \u00a0](?=\d{3})", "", regex=True), errors="coerce")
            if s.notna().any() and x.notna().sum() == s.notna().sum():
                d[c] = x
        elif pd.api.types.is_bool_dtype(d[c]):
            d[c] = d[c].astype(float)
    return d.reset_index(drop=True)


def _dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    t = s.astype(str).str.strip()
    m = t.str.extract(r"^(\d{4})\s*[-:/ ]?\s*[qQtT]\s*([1-4])$")
    if m.notna().all(axis=1).mean() > .95:
        return pd.to_datetime(dict(year=m[0].astype(float), month=(m[1].astype(float) - 1) * 3 + 1, day=1), errors="coerce")
    m = t.str.extract(r"^[qQtT]\s*([1-4])\s*[-:/ ]?\s*(\d{4})$")
    if m.notna().all(axis=1).mean() > .95:
        return pd.to_datetime(dict(year=m[1].astype(float), month=(m[0].astype(float) - 1) * 3 + 1, day=1), errors="coerce")
    m = t.str.extract(r"^(\d{4})\s*[mM]\s*(\d{1,2})$")
    if m.notna().all(axis=1).mean() > .95:
        return pd.to_datetime(dict(year=m[0].astype(float), month=m[1].astype(float), day=1), errors="coerce")
    return pd.to_datetime(t, errors="coerce", format="mixed", dayfirst=bool(t.str.match(r"^\d{1,2}/\d{1,2}/\d{4}").mean() > .5))


class Panel:
    """A panel with integer unit and time codes; labels are kept for tables and figures."""

    def __init__(self, df, idv, tv):
        if idv == tv:
            raise DataError("The unit and the time variable must be different columns.")
        d = df[df[idv].notna() & df[tv].notna()].copy()
        if d.empty:
            raise DataError("The unit or the time variable is empty.")
        self.idv, self.tv = idv, tv
        ids = pd.Series(d[idv].unique())
        try:
            ids = ids.sort_values()
        except TypeError:
            ids = ids.astype(str).sort_values()
            d[idv] = d[idv].astype(str)
        self.ids = [int(x) if isinstance(x, (float, np.floating)) and x == int(x) else x for x in ids]
        code = pd.Series(range(1, len(ids) + 1), index=list(ids))
        t = d[tv]
        self.freq = "n"
        if pd.api.types.is_numeric_dtype(t):
            v = t.to_numpy(float)
            u = np.unique(v)
            self.t0, self.step = u[0], (np.diff(u).min() if len(u) > 1 else 1.)
            c = (v - self.t0) / self.step
            if np.abs(c - np.round(c)).max() > .01:
                self.freq, self.levels = "rank", np.r_[u, u[-1] + np.median(np.diff(u)) * np.arange(1, 401)]
                c = np.searchsorted(u, v)
            k = np.round(c)
        else:
            x = _dates(t)
            if x.isna().mean() > .05:
                raise DataError(f"'{tv}' is not a time variable: use years, dates, or forms such as 2001q1 and 2001m3.")
            d, x = d[x.notna().to_numpy()], x[x.notna()]
            u = np.sort(x.unique())
            g = np.median(np.diff(u).astype("timedelta64[D]").astype(float)) if len(u) > 1 else 365
            self.freq = "Y" if g > 300 else "Q" if 80 < g < 100 else "M" if 27 < g < 32 else "W" if g == 7 else "rank"
            if self.freq == "rank":     # days, with weekends and holidays closed up
                k = np.searchsorted(u, x.to_numpy())
                self.levels = np.concatenate([u, u[-1] + np.median(np.diff(u).astype("int64")).astype("int64").astype(np.diff(u).dtype) * np.arange(1, 401)])
            else:
                o = x.dt.to_period(self.freq).map(lambda p: p.ordinal).to_numpy(float)
                self.t0 = o.min()
                k = o - self.t0
        num = [c for c in d.columns if c not in (idv, tv) and pd.api.types.is_numeric_dtype(d[c])]
        self.df = pd.concat([pd.DataFrame({"_id": d[idv].map(code).astype(int).to_numpy(), "_t": np.asarray(k, int)}),
                             d[num].astype(float).replace([np.inf, -np.inf], np.nan).reset_index(drop=True)], axis=1).sort_values(["_id", "_t"]).reset_index(drop=True)
        n = int(self.df.duplicated(["_id", "_t"]).sum())
        if n:
            raise DataError(f"{n} observations repeat a unit-period pair. Check that '{idv}' and '{tv}' identify each row.")
        self.vars = num
        self.sample = (int(self.df._t.min()), int(self.df._t.max()))

    # ------------------------------------------------------------- labels
    def time(self, k):
        """Codes to plot positions: numbers or dates."""
        k = np.asarray(k, float)
        if self.freq == "n":
            return np.round(self.t0 + self.step * k, 6)
        if self.freq == "rank":
            return self.levels[np.clip(k.astype(int), 0, len(self.levels) - 1)]
        return pd.PeriodIndex.from_ordinals((k + self.t0).astype(int), freq=self.freq).to_timestamp().to_numpy()

    def tlab(self, k):
        if self.freq == "n":
            return f"{self.t0 + self.step * k:g}"
        if self.freq == "rank":
            v = self.levels[int(k)]
            return str(pd.Timestamp(v).date()) if isinstance(v, np.datetime64) else str(v)
        p = pd.Period(ordinal=int(k + self.t0), freq=self.freq)
        return f"{p.year}q{p.quarter}" if self.freq == "Q" else f"{p.year}m{p.month:02d}" if self.freq == "M" else str(p.year) if self.freq == "Y" else str(p.start_time.date())

    def unit(self, code):
        return str(self.ids[int(code) - 1])

    # ------------------------------------------------------ gaps, balance
    def complete(self, fill=False, balance=False, longest=3):
        """fill: straight line through gaps of at most `longest` periods inside a unit.
        balance: the longest run of periods in which every unit has every variable. Returns the number of filled values."""
        n, d = 0, self.df
        if fill:
            o = []
            for i, g in d.groupby("_id"):
                g = g.set_index("_t").reindex(range(int(g._t.min()), int(g._t.max()) + 1))
                g["_id"] = i
                for v in self.vars:
                    x = g[v]
                    run = x.isna().groupby(x.notna().cumsum()).transform("sum")      # length of the gap
                    y = x.interpolate(limit_area="inside")
                    y[x.isna() & (run > longest)] = np.nan
                    n += int(y.notna().sum() - x.notna().sum())
                    g[v] = y
                o.append(g.rename_axis("_t").reset_index())
            d = pd.concat(o, ignore_index=True)
            d = d[d[self.vars].notna().any(axis=1)]
        if balance:
            N = d._id.nunique()
            c = d.dropna(subset=self.vars).groupby("_t").size()
            t = np.array(sorted(c.index[c == N]), int)
            if len(t) < 5:
                raise DataError("There are fewer than five periods in which every unit has every variable. Leave out some units, or remove the variable with the most missing values from the file.")
            r = max(np.split(t, np.flatnonzero(np.diff(t) > 1) + 1), key=len)
            d = d[d._t.between(r[0], r[-1])]
        self.df = d[self.df.columns].sort_values(["_id", "_t"]).reset_index(drop=True)
        self.df["_id"], self.df["_t"] = self.df["_id"].astype(int), self.df["_t"].astype(int)
        return n

    # ---------------------------------------------------- derived variables
    def lagged(self, v, l=1):
        s = self.df.set_index(["_id", "_t"])[v]
        i = pd.MultiIndex.from_arrays([self.df._id, self.df._t - l])
        return s.reindex(i).to_numpy()

    def unit_const(self, v):
        r = self.df.groupby("_id")[v].agg(["min", "max"])
        return bool((r["max"] - r["min"]).max() <= 1e-9 * (1 + r.abs().max().max()))

    def common(self, v):
        r = self.df.groupby("_t")[v].agg(["min", "max"])
        return bool((r["max"] - r["min"]).max() <= 1e-9 * (1 + r.abs().max().max()))

    def restrict(self, units, t0, t1):
        self.full = self.df                                 # every unit of the file, for averages over the whole panel
        self.df = self.df[self.df._id.isin(units) & self.df._t.between(t0, t1)].reset_index(drop=True)
        return self


class Series(Panel):
    """Time series that share one calendar. The unit of the parent class is a constant."""

    def __init__(self, df, tv=None):
        d = df.copy()
        d["_one"], d["_row"] = 1, np.arange(len(d))
        if tv is None:
            tv = "Observation"
            d[tv] = np.arange(1, len(d) + 1)
        super().__init__(d, "_one", tv)
        self.vars = [v for v in self.vars if v not in ("_one", "_row")]
        self.raw = [str(c) for c in df.columns]             # columns of the file
        self.rows = pd.Series(self.df._t.to_numpy(), self.df._row.astype(int)).reindex(range(len(df)))      # period of each row of the file
        k = np.arange(self.df._t.min(), self.df._t.max() + 1)
        self.df = self.df.drop(columns=["_one", "_row"], errors="ignore").set_index("_t").reindex(k).rename_axis("_t").reset_index()
        self.df["_id"] = 1
        self.per = {"M": 12, "Q": 4, "W": 52, "Y": 1}.get(self.freq, 1)

    def span(self, vs, extra=None):
        """Positions of the longest stretch in which every variable is observed."""
        ok = self.df[list(vs)].notna().all(axis=1).to_numpy()
        if extra is not None and extra.shape[1]:
            ok = ok & np.isfinite(extra).all(1)
        if not ok.any():
            raise DataError("The chosen variables have no period in common.")
        i = np.flatnonzero(ok)
        return max(np.split(i, np.flatnonzero(np.diff(i) > 1) + 1), key=len)

    def get(self, vs, extra=None):
        """Values (periods x variables) of the longest complete stretch and their time codes. extra: more columns, one row for each period."""
        i = self.span(vs, extra)
        D = self.df[list(vs)].to_numpy(float)
        return (D if extra is None else np.column_stack([D, extra]))[i], self.df._t.to_numpy()[i]

    def restrict(self, t0, t1):
        self.win, self.full = (t0, t1), self.df             # every period of the file stays in full: lags may reach back before the first period in use
        self.df = self.df[self.df._t.between(t0, t1)].reset_index(drop=True)
        return self

    def new(self, v, op, prm, w=None):
        """Values of a transformed series on the whole calendar, its name and a remark. Means and parameters use the periods in use only."""
        F = getattr(self, "full", self.df)
        if op == "res":                                      # a series computed by a page, kept with the labels of its periods
            m = dict(zip(*prm["val"]))
            y = np.array([m.get(self.tlab(t), np.nan) for t in F._t], float)
            if not np.isfinite(y).any():
                raise DataError(f"{prm['name']} belongs to another calendar.")
            return y, prm["name"], prm["say"]
        k = {a: b for a, b in prm.items() if a != "on"}
        try:
            for a in [v] + ([prm["on"]] if prm.get("on") else []):
                if a not in F:
                    raise DataError(f"{a} is no longer in the data.")
            if prm.get("on"):
                k["o"] = F[prm["on"]].to_numpy(float)
            t = F._t.to_numpy()
            if k.get("b") is not None:
                k["b"] = int(np.searchsorted(t, k["b"]))
            w = w or getattr(self, "win", None)
            y, say = transf.apply(op, F[v].to_numpy(float), t + (int(self.t0) if self.freq in ("M", "Q") else 0), self.per, None if w is None else (t >= w[0]) & (t <= w[1]), **k)
        except ModelError as e:
            raise DataError(f"{transf.OPS[op][1]} of {v}: {e}")
        return y, transf.name(op, v, prm), say

    def derive(self, v, op, prm, w=None):
        """Adds the transformed series to the data; returns its name and a remark."""
        y, n, say = self.new(v, op, prm, w)
        if n in getattr(self, "raw", []):
            raise DataError(f"The file already has a column called {n}. Type another name.")
        for F in {id(a): a for a in (getattr(self, "full", self.df), self.df)}.values():
            F[n] = y if len(F) == len(y) else y[np.searchsorted(self.full._t, F._t)]
        if n not in self.vars:
            self.vars.append(n)
        if getattr(self, "how", None) and op != "res":
            self.fill(self.how, [n])
        return n, say

    def merged(self, file, names, dummies=None):
        """The file as it was read, same rows and columns, with the created series added on the right. dummies: name -> function of the periods."""
        d, F = file.copy(), getattr(self, "full", self.df).set_index("_t")
        for n in names:
            d[n] = F[n].reindex(self.rows).to_numpy()
        ok = self.rows.notna().to_numpy()
        for n, g in (dummies or {}).items():
            x = np.full(len(d), np.nan)
            x[ok] = g(self.rows[ok].astype(int).to_numpy())
            d[n] = x
        return d

    def drop(self, names):
        self.vars = [v for v in self.vars if v not in names]
        for F in {id(a): a for a in (getattr(self, "full", self.df), self.df)}.values():
            F.drop(columns=[n for n in names if n in F], inplace=True)

    def fill(self, how, vs=None):
        n = 0
        for v in vs or self.vars:
            x = self.df[v]
            if x.isna().any() and x.notna().sum() > 3:
                y = impute(x.to_numpy(float), how, self.per)
                n += int(np.isfinite(y).sum() - x.notna().sum())
                self.df[v] = y
        return n


HOW = {"linear": "Straight line", "spline": "Cubic spline", "kalman": "Kalman smoother (local level)", "season": "Seasonal: same season, then line", "locf": "Last value carried forward", "mean": "Mean of the series"}


def to_excel(d, notes=None):
    b = io.BytesIO()
    d = d.copy()
    for c in d:
        if isinstance(d[c].dtype, pd.DatetimeTZDtype):      # Excel has no time zones
            d[c] = d[c].dt.tz_localize(None)
    with pd.ExcelWriter(b, engine="xlsxwriter", datetime_format="yyyy-mm-dd") as w:
        for n, x in [("Data", d)] + ([("Created series", notes)] if notes is not None and len(notes) else []):
            x.replace([np.inf, -np.inf], np.nan).to_excel(w, sheet_name=n, index=False, freeze_panes=(1, 0))
            w.sheets[n].set_column(0, max(0, len(x.columns) - 1), 14 if n == "Data" else 28)
    return b.getvalue()


def to_stata(d, labels=None):
    """Stata 14 or later. Names that Stata does not accept are changed, and the variable label keeps the old name."""
    d, new, lab = d.copy(), {}, {}
    for c in d.columns:
        n = re.sub(r"\W", "_", str(c)) or "v"
        n = n0 = ("_" + n if n[0].isdigit() else n)[:32]
        j = 2
        while n.lower() in {a.lower() for a in new.values()} or n in ("_n", "_N", "_all", "_cons", "if", "in", "using", "with", "byte", "int", "long", "float", "double"):
            n, j = f"{n0[:28]}_{j}", j + 1
        new[c] = n
        t = (labels or {}).get(c, "")
        lab[n] = ((f"{c}: {t}" if t else str(c)) if n != c else t)[:80]
        x = d[c]
        if x.dtype == object and x.notna().any() and x.dropna().map(lambda a: hasattr(a, "strftime")).all():      # dates stored one by one
            d[c] = x = pd.to_datetime(x, errors="coerce")
        if isinstance(x.dtype, pd.DatetimeTZDtype):
            d[c] = x.dt.tz_localize(None)
        elif x.dtype == object or pd.api.types.is_string_dtype(x):
            d[c] = x.map(lambda a: "" if pd.isna(a) else str(a)).astype(object)
        elif pd.api.types.is_numeric_dtype(x) and not isinstance(x.dtype, pd.CategoricalDtype):
            d[c] = x.astype(float).replace([np.inf, -np.inf], np.nan)
    day = {new[c]: "td" if (d[c].dropna() == d[c].dropna().dt.normalize()).all() else "tc" for c in d if pd.api.types.is_datetime64_any_dtype(d[c])}
    b = io.BytesIO()
    d.rename(columns=new).to_stata(b, write_index=False, version=118, convert_dates=day, variable_labels=lab)
    return b.getvalue()


def impute(x, how="linear", per=1):
    """Fills gaps inside the series; its ends are left as they are."""
    x = np.asarray(x, float).copy()
    i = np.flatnonzero(np.isfinite(x))
    a, b = i[0], i[-1]
    m = np.flatnonzero(~np.isfinite(x[a:b + 1])) + a
    if not len(m):
        return x
    if how == "season" and per > 1:
        t = np.arange(len(x))
        tr = np.interp(t, i, x[i])
        k = np.ones(per) / per
        lv = np.convolve(np.pad(tr, per, mode="edge"), k, "same")[per:-per]
        r = x - lv
        s = np.array([np.nanmean(r[q::per]) if np.isfinite(r[q::per]).any() else 0. for q in range(per)])
        s -= s.mean()
        x[m] = np.interp(m, i, x[i] - s[i % per]) + s[m % per]
    elif how == "spline":
        from scipy.interpolate import CubicSpline
        x[m] = CubicSpline(i, x[i])(m)
    elif how == "kalman":
        from statsmodels.tsa.statespace.structural import UnobservedComponents
        r = UnobservedComponents(x[a:b + 1], "llevel").fit(disp=0)
        x[m] = r.smoothed_state[0][m - a]
    elif how == "locf":
        x[m] = x[i[np.searchsorted(i, m) - 1]]
    elif how == "mean":
        x[m] = x[i].mean()
    else:
        x[m] = np.interp(m, i, x[i])
    return x
