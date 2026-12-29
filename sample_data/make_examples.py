"""Simulated examples of the forecasting pages. Every number is fictitious."""
import json, os
import numpy as np
import pandas as pd
D = os.path.dirname(os.path.abspath(__file__))
R = np.random.default_rng(77)
EX = {}


def save(k, d, title, **e):
    d.to_csv(os.path.join(D, k + ".csv"), index=False, float_format="%.5g")
    EX[k] = dict(title=title, **e)


def per(a, n, f):
    p = pd.period_range(a, periods=n, freq=f)
    return p.strftime("%Ym%m") if f == "M" else [f"{q.year}q{q.quarter}" for q in p] if f == "Q" else p.year


# monthly sales with a season, a trend that bends, promotions, price and an internet index; the predictors are known one year ahead
n, H = 240, 12
t = np.arange(n + H)
sea = np.array([-.16, -.13, -.02, .0, .04, .02, -.05, -.07, .01, .05, .12, .28])
slope = np.where(t < 110, .006, .0028)
pro = (R.random(n + H) < .18).astype(float)
price = 10 + np.cumsum(R.normal(.01, .08, n + H))
web = np.zeros(n + H)
u = np.zeros(n + H)
for i in range(1, n + H):
    web[i] = .8 * web[i - 1] + R.normal(0, .5)
    u[i] = .55 * u[i - 1] + R.normal(0, .022)
ly = 5 + np.cumsum(slope) + sea[t % 12] + .11 * pro - .03 * (price - 10) + .02 * np.r_[0, web[:-1]] + u
y = np.exp(ly)
y[150] *= .72
y[n:] = np.nan
save("sales", pd.DataFrame(dict(month=per("2005-01", n + H, "M"), sales=y, promotion=pro, price=price, web_index=50 + 8 * web)), "Monthly sales of a shop", time="month", season=12, target="sales", x=["promotion", "price", "web_index"], h=12,
     say="Sales of a fictitious shop, 2005 to 2024, with a season, a trend that slows down, promotions and one unusual month. Promotions, price and the internet index are known for 2025.")

# quarterly macroeconomic series with two regimes, common trends and drifting volatility
n = 200
st = np.zeros(n, int)
for i in range(1, n):
    st[i] = R.random() < (.05 if st[i - 1] == 0 else .75)
vol = np.exp(np.cumsum(R.normal(0, .06, n)) * .7) * np.where(np.arange(n) > 100, .65, 1.)
g, inf, r_, unr = np.zeros(n), np.full(n, 2.5), np.full(n, 4.), np.full(n, 6.)
for i in range(1, n):
    g[i] = np.where(st[i], -.9, .85) + .3 * g[i - 1] - .06 * (r_[i - 1] - inf[i - 1] - 1.5) + .55 * vol[i] * R.normal()
    inf[i] = .35 + .86 * inf[i - 1] + .14 * g[i - 1] + .32 * vol[i] * R.normal()
    r_[i] = .1 + .88 * r_[i - 1] + .17 * inf[i] + .1 * g[i] + .22 * vol[i] * R.normal()
    unr[i] = .35 + .945 * unr[i - 1] - .13 * (g[i] - .6) + .12 * R.normal()
gdp = 100 * np.exp(np.cumsum(g + .25) / 100)
cons = np.exp(np.log(gdp) * .97 + .05 + np.convolve(R.normal(0, .004, n), .8 ** np.arange(20))[:n])
spread = 1.2 - .5 * np.r_[st[2:], 0, 0] + np.convolve(R.normal(0, .2, n), .7 ** np.arange(15))[:n]
survey = 50 + 4 * np.r_[g[1:], g[-1]] + R.normal(0, 1.6, n)
save("macro", pd.DataFrame(dict(quarter=per("1975-01", n, "Q"), gdp=gdp, consumption=cons, growth=g, inflation=inf, interest=r_, unemployment=unr, spread=spread, survey=survey)), "Quarterly economy with recessions", time="quarter", season=4, target="growth", x=["inflation", "interest", "spread"], h=8,
     say="A fictitious economy, 1975 to 2024: output, consumption, inflation, interest, unemployment, a yield spread and a survey. Growth moves between two regimes, and the shocks become smaller after 2000.")

# threshold and cycle: a yearly animal population kind of series
n = 160
z = np.zeros(n + 50)
for i in range(2, n + 50):
    z[i] = (.6 + 1.25 * z[i - 1] - .35 * z[i - 2] if z[i - 2] <= .8 else 1.5 + 1.35 * z[i - 1] - 1.15 * z[i - 2] + .1) + R.normal(0, .22)
save("cycle", pd.DataFrame(dict(year=np.arange(1865, 1865 + n), population=np.exp(6 + .55 * z[50:]))), "Yearly population with an uneven cycle", time="year", season=1, target="population", x=[], h=10,
     say="A fictitious population that rises slowly and falls fast: a cycle that a linear model cannot draw.")

# daily returns with leverage, and realised variance
n = 1500
h, e, s2 = np.zeros(n), np.zeros(n), np.zeros(n)
h[0] = 1
v = R.standard_t(6, n) / np.sqrt(1.5)
for i in range(1, n):
    h[i] = .025 + .03 * e[i - 1] ** 2 + .10 * e[i - 1] ** 2 * (e[i - 1] < 0) + .90 * h[i - 1]
    e[i] = np.sqrt(h[i]) * v[i]
ret = .03 + e
p = 100 * np.exp(np.cumsum(ret) / 100)
rng_ = np.sqrt(h) * np.abs(R.normal(1.55, .35, n)) / 100
op = p * np.exp(R.normal(0, .15, n) * np.sqrt(h) / 100)
hi = np.maximum(p, op) * (1 + rng_ * .33)
lo = np.minimum(p, op) * (1 - rng_ * .33)
save("market", pd.DataFrame(dict(day=pd.bdate_range("2019-01-02", periods=n).strftime("%Y-%m-%d"), price=p, returns=ret, realized_variance=h * R.gamma(12, 1 / 12, n), open=op, high=hi, low=lo, volume=np.exp(10 + .3 * np.log(h) + R.normal(0, .25, n)))), "Daily prices and returns", time="day", season=5, target="returns", x=[], h=10,
     say="A fictitious share: price, returns in per cent, realised variance, opening, highest and lowest price. Bad news raises the volatility more than good news.")

# demand with many zeros, and counts
n = 208
t = np.arange(n)
m = .55 + .25 * np.sin(2 * np.pi * t / 52)
sp = np.where(R.random(n) < m * .55, R.poisson(6, n) + 1, 0)
lam = np.zeros(n)
ct = np.zeros(n, int)
for i in range(n):
    lam[i] = 2 + .35 * (ct[i - 1] if i else 5) + .35 * (lam[i - 1] if i else 5)
    ct[i] = R.poisson(lam[i])
save("demand", pd.DataFrame(dict(week=pd.date_range("2021-01-04", periods=n, freq="W-MON").strftime("%Y-%m-%d"), spare_part=sp, visits=ct)), "Weekly demand with many zeros", time="week", season=1, target="spare_part", x=[], h=8,
     say="Weekly demand for a spare part, with many weeks without demand, and the number of visits to a workshop.")

# adoption of a new product
n = 20
N = 0.
a = []
for i in range(n):
    q = (.008 + .42 * N / 5200) * (5200 - N) * np.exp(R.normal(0, .07))
    a.append(q)
    N += q
save("adoption", pd.DataFrame(dict(year=np.arange(2005, 2005 + n), adopters=a, users=np.cumsum(a))), "Adoption of a new product", time="year", season=1, target="users", x=[], h=8,
     say="New users per year and total users of a fictitious product: an S-shaped curve.")

# hourly load with a daily and a weekly season
n = 24 * 7 * 10
t = np.arange(n)
hd = t % 24
day = np.sin(2 * np.pi * (hd - 8) / 24) + .45 * np.sin(4 * np.pi * (hd - 5) / 24)
wk = np.where((t // 24) % 7 >= 5, -.12, .03)
tp = 14 + 7 * np.sin(2 * np.pi * (hd - 9) / 24) + np.repeat(np.convolve(R.normal(0, 1.4, 70), .7 ** np.arange(10))[:70], 24)
u = np.convolve(R.normal(0, .011, n), .82 ** np.arange(40))[:n]
save("load", pd.DataFrame(dict(hour=t + 1, load=1000 * np.exp(.16 * day + wk + .011 * np.maximum(tp - 18, 0) + .008 * np.maximum(12 - tp, 0) + u), temperature=tp)), "Hourly electricity load", time="hour", season=24, target="load", x=["temperature"], h=48,
     say="Ten weeks of a fictitious electricity load with a daily and a weekly season, and the temperature.")

# regions and products that add up
n = 132
t = np.arange(n)
C = {}
for i, a in enumerate("North South East".split()):
    for j, b in enumerate("A B".split()):
        w = np.cumsum(R.normal(.12 + .05 * j, .9, n))
        C[f"{a}_{b}"] = 60 + 15 * i + 10 * j + w + (6 + 2 * i) * np.sin(2 * np.pi * (t + 2 * j) / 12) + R.normal(0, 2, n)
Z = pd.DataFrame(C)
save("regions", pd.concat([pd.Series(per("2014-01", n, "M"), name="month"), Z.sum(axis=1).rename("Total"), *[Z[[c for c in Z if c.startswith(a)]].sum(axis=1).rename(a) for a in "North South East".split()], Z], axis=1), "Sales by region and product", time="month", season=12, target="Total", x=[], h=12,
     say="Monthly sales of three regions and two products; regions add up to the total.")

# nowcasting: monthly indicators with different delays, quarterly output
n = 240
f = np.zeros(n)
for i in range(1, n):
    f[i] = .87 * f[i - 1] + R.normal(0, .5) - (4.5 if i in (100, 101) else 0) + (2.5 if i == 104 else 0)
ind = {k: a * f * b + R.normal(0, c, n) for k, a, b, c in (("industry", 1, .9, .55), ("retail", 1, .7, .7), ("exports", 1, .8, .9), ("survey", 1, 1.1, .45), ("credit", 1, .4, .6), ("jobs", 1, .6, .35))}
q = np.full(n, np.nan)
for i in range(2, n, 3):
    q[i] = .5 + .33 * f[i - 2:i + 1].mean() + R.normal(0, .14)
d = pd.DataFrame(dict(month=per("2005-01", n, "M"), gdp_growth=q) | ind)
for k, l in (("industry", 2), ("retail", 1), ("exports", 2), ("credit", 1), ("jobs", 1), ("gdp_growth", 3)):
    d.loc[n - l:, k] = np.nan
save("nowcast", d, "Monthly indicators and quarterly output", time="month", season=12, target="gdp_growth", x=["industry", "retail", "exports", "survey", "credit", "jobs"], h=3,
     say="Six monthly indicators that are published with different delays, and output growth, known only for each third month and one quarter late.")

# a planner corrects the forecasts of a program
R2 = np.random.default_rng(77)
n = 96
t = np.arange(n)
pr = (R2.random(n) < .14).astype(float)
z = 400 + 1.6 * t + 45 * np.sin(2 * np.pi * (t - 3) / 12)
b = z + np.convolve(R2.normal(0, 14, n), .6 ** np.arange(12))[:n]
y = b + 70 * pr + R2.normal(0, 10, n)
sy = z + .6 * np.r_[0, (y - z)[:-1] * (1 - pr[:-1])] + R2.normal(0, 4, n)
adj = np.where(pr == 1, 78 + R2.normal(0, 14, n), np.where(R2.random(n) < .55, R2.normal(9, 13, n), 0))
save("planner", pd.DataFrame(dict(month=per("2017-01", n, "M"), demand=y, program_forecast=sy, planner_forecast=sy + adj, promotion=pr)), "Forecasts of a program and of a planner", time="month", season=12, target="demand", x=["promotion"], h=6,
     say="Demand of a fictitious product, the forecast of a program made one month before, and the same forecast after a planner changed it. The planner knows of promotions and is somewhat optimistic.")

# a new index that starts late and an old one that covers the past
n = 160
t = np.arange(n)
c = np.cumsum(R2.normal(.35, 1.1, n))
nw = 100 + 1.15 * c + 3 * np.sin(2 * np.pi * t / 4) + R2.normal(0, .6, n)
od = 62 + .8 * c + 2 * np.sin(2 * np.pi * t / 4) + R2.normal(0, .8, n)
rl = 40 + .9 * c + np.cumsum(R2.normal(0, .35, n)) + R2.normal(0, .8, n)
nw[:44] = np.nan
od[124:] = np.nan
save("splice", pd.DataFrame(dict(quarter=per("1985-01", n, "Q"), new_index=nw, old_index=od, industry=rl)), "A new index and the old one it replaced", time="quarter", season=4, target="new_index", x=["old_index", "industry"], h=8,
     say="A fictitious index that starts in 1996, the older index that ended in 2015, and industrial output for the whole time. Made for carrying a series back into the past.")

# the data on which most fuzzy methods were first shown
save("enrolments", pd.DataFrame(dict(year=np.arange(1971, 1993), enrolments=[13055, 13563, 13867, 14696, 15460, 15311, 15603, 15861, 16807, 16919, 16388, 15433, 15497, 15145, 15163, 15984, 16859, 18150, 18970, 19328, 19337, 18876])), "Enrolments of the University of Alabama", time="year", season=1, target="enrolments", x=[], h=3,
     say="Real data. Students enrolled from 1971 to 1992 (Song and Chissom 1993), the series on which most fuzzy time series methods were first shown.")

# first releases and final values
R3 = np.random.default_rng(311)
n = 100
g = np.zeros(n)
for i in range(1, n):
    g[i] = .25 + .55 * g[i - 1] + R3.normal(0, .42)
sv = 1.1 * g + R3.normal(0, .35, n)
f1 = .8 * g + .02 + R3.normal(0, .2, n)
f2 = .9 * g + .03 + R3.normal(0, .13, n)
f3 = .97 * g + R3.normal(0, .07, n)
fin = g.copy()
fin[-5:], f3[-2:] = np.nan, np.nan
f2[-1] = np.nan
save("releases", pd.DataFrame(dict(quarter=per("2000-01", n, "Q"), first=f1, second=f2, third=f3, final=fin, survey=sv)), "First releases and final values of growth", time="quarter", season=4, target="final", x=["first", "second", "third"], h=4,
     say="Three successive releases of a fictitious growth rate and its final value, which is not yet known for the last five quarters. Made for the study of data revisions.")

# counts that are reported with a delay
n, K = 150, 8
lam = 120 * np.exp(np.cumsum(R3.normal(.002, .035, n))) * np.array([1, 1.05, 1.02, 1, .95, .7, .6])[np.arange(n) % 7]
p = np.array([.32, .25, .15, .1, .07, .05, .035, .025])
C = np.empty((n, K))
for i in range(n):
    q = p * np.where((i + np.arange(K)) % 7 >= 5, .35, 1.) * np.exp(R3.normal(0, .12, K))
    C[i] = R3.poisson(R3.gamma(40, lam[i] / 40) * q / q.sum())
    C[i, np.arange(K) > n - 1 - i] = np.nan
save("reports", pd.DataFrame(dict(day=pd.date_range("2024-07-01", periods=n).strftime("%Y-%m-%d")) | {f"delay_{k}": C[:, k] for k in range(K)}), "Daily counts that are reported late", time="day", season=7, target="delay_0", x=[f"delay_{k}" for k in range(1, K)], h=7,
     say="Fictitious daily events by the number of days until they were reported. For the last seven days a part of the reports is still missing.")

# forecasts of others, to be evaluated
R4 = np.random.default_rng(412)
n = 144
lat, vol = np.zeros(n), np.ones(n)
rec = np.zeros(n)
for i in range(1, n):
    rec[i] = R4.random() < (.88 if rec[i - 1] else .035)
    vol[i] = np.exp(.9 * np.log(vol[i - 1]) + R4.normal(0, .12))
    lat[i] = .7 * lat[i - 1] + .3 * (.9 - 2.2 * rec[i]) + R4.normal(0, .25)
y = lat + .5 * vol * R4.standard_normal(n)
z = np.r_[0, y[:-1]]
good = lat + R4.normal(0, .22, n)
mid = .75 * lat + .15 + R4.normal(0, .25, n)
mid[90:] = lat[90:] * .4 + R4.normal(0, .5, n - 90)
sv = lat + .28 + R4.normal(0, .2, n)
ar = .2 + .55 * z
nn = lat * 1.25 + R4.normal(0, .42, n)
pr = 1 / (1 + np.exp(-(-2.2 + 3.6 * rec + R4.normal(0, 1.1, n))))
p2 = np.clip(.5 + .75 * (pr - .5) + R4.normal(0, .16, n), .01, .99)
save("forecasts", pd.DataFrame(dict(month=per("2013-01", n, "M"), actual=y, naive=z, ar_model=ar, factor_model=good, network=nn, bridge=mid, survey=sv, sd_ar=np.full(n, .72), sd_factor=np.sqrt(.25 * vol ** 2 + .05), sd_network=.38 * vol, recession=rec.astype(int), prob_model=pr, prob_survey=p2)), "Outcomes and the forecasts of six methods", time="month", season=12, target="actual", x=["naive", "ar_model", "factor_model", "network", "bridge", "survey"], h=1,
     say="A fictitious growth rate, forecasts of six methods made one month ahead, standard deviations of three of them, a recession indicator and two series of recession probabilities. Made for the evaluation pages.")

# forecasts of one date made at several horizons
n, K = 120, 8
e = R4.normal(0, 1, n + 60)
psi = .85 ** np.arange(60)
act = np.array([1.5 + psi @ e[t + 60 - np.arange(60)] for t in range(n)])
HZ = dict(quarter=per("1995-01", n, "Q"), actual=act)
for h in range(1, K + 1):
    f = np.array([1.5 + psi[h:] @ e[t + 60 - np.arange(h, 60)] for t in range(n)])
    HZ[f"h{h}"] = f + R4.normal(0, .12, n) + (.06 * (h - 3) if h > 3 else 0)
save("horizons", pd.DataFrame(HZ), "Forecasts of the same date made one to eight quarters before", time="quarter", season=4, target="actual", x=[f"h{h}" for h in range(1, K + 1)], h=1,
     say="Each row is a target date of a fictitious series; h1 is the forecast made one quarter before, h8 the one made eight quarters before.")

# yearly series for the study of the far future
R5 = np.random.default_rng(77)
n = 60
yr = np.arange(1965, 1965 + n)
u = np.zeros(n)
for i in range(1, n):
    u[i] = .55 * u[i - 1] + R5.normal(0, .017)
gdp = 40 * np.exp(np.cumsum(np.linspace(.042, .026, n)) + u)
z1, z2 = np.linspace(2.6, -3., n) + np.cumsum(R5.normal(0, .035, n)), -6.4 + .095 * np.arange(n) + np.cumsum(R5.normal(0, .06, n))
e0, e1, e2 = np.exp(z1), np.ones(n), np.exp(z2)
S5 = np.column_stack([e0, e1, e2]) / (e0 + e1 + e2)[:, None] * 100
use = 3.1 * gdp ** .82 * np.exp(-.006 * np.arange(n)) * np.exp(R5.normal(0, .012, n))
em = use * (S5 @ [.95, .62, .05]) / 100 * np.exp(R5.normal(0, .01, n))
q5 = np.round(.02 * np.exp(.19 * np.arange(n) - .0011 * np.arange(n) ** 2 + np.cumsum(R5.normal(0, .07, n))), 5)
cum = np.cumsum(q5) + .08
v5 = np.r_[0, R5.normal(0, .075, n - 1)]
c5 = 900 * (cum / cum[0]) ** -.31 * np.exp(np.cumsum(v5 + .19 * np.r_[0, v5[:-1]]) * .6)
w5 = np.zeros(n)
for i in range(1, n):
    w5[i] = min(.05 + .0155 * i, .93) * w5[i - 1] + R5.normal(0, 1)
save("energy", pd.DataFrame(dict(year=yr, gdp=gdp, energy_use=use, emissions=em, coal_share=S5[:, 0], oil_gas_share=S5[:, 1], renewables_share=S5[:, 2], new_capacity=q5, unit_cost=c5, water_stress=52 + .12 * np.arange(n) + 2.1 * w5)), "Energy transition of a fictitious country", time="year", season=1, target="gdp", x=["energy_use", "emissions"], h=15,
     say="Sixty simulated years, 1965 to 2024: output, energy, emissions, shares of three sources, capacity and unit cost of a new technology, and an index of water stress. Made for the foresight pages.")

demo = dict(title="Monthly series of a fictitious economy", time="month", season=12, target="activity", x=["oil", "interest"], h=12, say="Eight simulated monthly series, 2000 to 2024: exchange rate, oil price, activity, shares, inflation, interest, uncertainty, debt.")
EX = {"sales": EX.pop("sales"), "macro": EX.pop("macro")} | EX | {"demo_series": demo,
      "uk_prices_rates": dict(title="UK prices and interest rates", time="quarter", season=4, target="uk_prices", x=["uk_rate"], h=8, say="Real data. Six quarterly series of Johansen and Juselius (1992), 1972 to 1987."),
      "uk_seatbelts": dict(title="UK road casualties", time="month", season=12, target="drivers_killed", x=["petrol_price", "seatbelt_law"], h=12, say="Real data. Monthly casualties, 1969 to 1984; the seat belt law began in February 1983 (Harvey and Durbin 1986).")}
json.dump(EX, open(os.path.join(D, "examples.json"), "w", encoding="utf8"), indent=1, ensure_ascii=False)
for k in EX:
    print(k, pd.read_csv(os.path.join(D, k + ".csv")).describe().T[["count", "mean", "std", "min", "max"]].round(2).to_string()[:900])
