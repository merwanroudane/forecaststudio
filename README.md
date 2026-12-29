![Forecast Studio](docs/images/banner.png)

# Forecast Studio

Forecasting of time series in the browser: 313 pages in 17 parts, from the first look at a series to foresight. Traditional and advanced econometric models, machine learning, deep networks, fuzzy time series, foundation models, hybrids of econometrics and learning, nowcasting, every type of forecast, evaluation, and scenarios for the long term.

Developed by **Dr Merwan Roudane** ([merwanroudane920@gmail.com](mailto:merwanroudane920@gmail.com), [github.com/merwanroudane](https://github.com/merwanroudane)).
Everything is computed in Python: Stata, R and MATLAB are not needed. The pages name the programs that offer the same methods.

## The 17 parts

| Part | Pages | What it holds |
|---|---|---|
| **Before forecasting** | 43 | Plan, all checks at once, season, trend, cycle, wavelets, sixteen families of unit-root tests, nonlinearity, chaos, bubbles, leading series, design of the test |
| **Problems and solutions** | 16 | Season, trend, outliers, breaks, changing variance, gaps, zeros, short samples, collinear predictors: treat the series, or use a model that contains the feature, and compare both |
| **Traditional linear models** | 23 | The benchmarks and the classical linear models of econometrics. |
| **Traditional nonlinear models** | 11 | Growth curves, thresholds, smooth transitions, changing variance and counts. |
| **Competition winners** | 15 | The methods that did best in the M competitions. |
| **Advanced linear models** | 12 | State space, long memory, Bayesian and large systems, changing coefficients. |
| **Advanced nonlinear models** | 14 | Regimes, score-driven models, functional coefficients, advanced volatility and changing systems. |
| **Machine learning** | 34 | Learners on lagged values. Every option is ready; one button runs the forecast. |
| **Deep learning** | 29 | Neural networks for sequences, with all their variants. |
| **Fuzzy time series and neuro-fuzzy** | 40 | Fuzzy sets, relations and rules: the ordinary methods, richer sets, rules that learn, fuzzy regression, and hybrids with econometrics and artificial intelligence. |
| **Foundation models** | 4 | Models that were trained on many series before they see yours. |
| **Hybrid models** | 14 | Econometrics and artificial intelligence joined in one forecast. |
| **Combination of forecasts** | 3 | Weights, pools and stacking. |
| **Types of forecast** | 14 | Rolling, direct, hierarchical, quantile, event, conditional and more. |
| **Nowcasting** | 11 | The present, before the statistics are published. |
| **Evaluation** | 8 | Criteria, tests and diagnostics for any forecasts, including your own. |
| **Foresight** | 22 | The long term, where several futures are possible. |

[All pages, one by one](docs/METHODS.md)

## One button

- **Compare many methods** runs methods of every kind on the same past dates, ranks and tests them, combines them and forecasts.
- **Automatic search** does the same for learners and networks: it tunes the best ones, stacks them, and measures the result on dates that took no part in the choice.
- **All methods, one button** in the part on nowcasting compares bridge equations, MIDAS, learners, factor models and mixed-frequency VARs.

Every algorithm opens with all its options set. Three levels of effort (quick, balanced, thorough) change them together, and each option can be changed by hand.

## Every method has the same order

1. **Before the model**: the tests that the method needs, with a remark on what they mean for it.
2. **The forecast**: table, fan chart, distribution at each horizon, probabilities, simulated futures.
3. **The model**: parameters, components, importance of the predictors, curves of learning.
4. **Test period**: the method goes back to past dates and is compared with simple methods, with tests of the difference.
5. **Errors after the model**: bias, memory, variance, distribution, coverage of the intervals.
6. **Sensitivity**: how the forecast changes with the options.
7. **Save**: Word, Excel, LaTeX, web page and figures at print size, for all results or for one table or figure.

## A look at the app

| Compare many methods | One method |
|---|---|
| ![Comparison](docs/images/race.png) | ![Forecast](docs/images/ets.png) |
| **Deep learning** | **Fuzzy time series** |
| ![Network](docs/images/lstm.png) | ![Fuzzy sets](docs/images/fuzzy.png) |
| **Nowcasting** | **Foresight** |
| ![News](docs/images/news.png) | ![Structural analysis](docs/images/micmac.png) |

The pictures use simulated examples that come with the app.

## Foundation models on a small computer

Chronos and TimesFM run in a process of their own, which gives the memory back when it ends. The page reads the free memory first, offers the models that fit, and can use half precision. Nothing is downloaded without a click. Install them with `pip install -r requirements-models.txt`. For larger models (Sundial, Timer, TiRex, Toto, FlowState and others) the app writes a program for an online notebook, reads the file of forecasts and evaluates it like any other method.

## Data

One row for each period, and a column for the date if there is one. Yearly, quarterly, monthly, weekly, daily and numbered periods. Formats: xlsx, xls, xlsm, xlsb, ods, csv, txt, tsv, dta, sav, parquet, json, rds, rdata. Known future values of predictors stand in the rows after the last value of the target. Pages with tables of experts, actors or forecasts of your own accept typing, pasting and files.

The app comes with these examples:

- **Monthly sales of a shop**: Sales of a fictitious shop, 2005 to 2024, with a season, a trend that slows down, promotions and one unusual month. Promotions, price and the internet index are known for 2025.
- **Quarterly economy with recessions**: A fictitious economy, 1975 to 2024: output, consumption, inflation, interest, unemployment, a yield spread and a survey. Growth moves between two regimes, and the shocks become smaller after 2000.
- **Yearly population with an uneven cycle**: A fictitious population that rises slowly and falls fast: a cycle that a linear model cannot draw.
- **Daily prices and returns**: A fictitious share: price, returns in per cent, realised variance, opening, highest and lowest price. Bad news raises the volatility more than good news.
- **Weekly demand with many zeros**: Weekly demand for a spare part, with many weeks without demand, and the number of visits to a workshop.
- **Adoption of a new product**: New users per year and total users of a fictitious product: an S-shaped curve.
- **Hourly electricity load**: Ten weeks of a fictitious electricity load with a daily and a weekly season, and the temperature.
- **Sales by region and product**: Monthly sales of three regions and two products; regions add up to the total.
- **Monthly indicators and quarterly output**: Six monthly indicators that are published with different delays, and output growth, known only for each third month and one quarter late.
- **Forecasts of a program and of a planner**: Demand of a fictitious product, the forecast of a program made one month before, and the same forecast after a planner changed it. The planner knows of promotions and is somewhat optimistic.
- **A new index and the old one it replaced**: A fictitious index that starts in 1996, the older index that ended in 2015, and industrial output for the whole time. Made for carrying a series back into the past.
- **Enrolments of the University of Alabama**: Real data. Students enrolled from 1971 to 1992 (Song and Chissom 1993), the series on which most fuzzy time series methods were first shown.
- **First releases and final values of growth**: Three successive releases of a fictitious growth rate and its final value, which is not yet known for the last five quarters. Made for the study of data revisions.
- **Daily counts that are reported late**: Fictitious daily events by the number of days until they were reported. For the last seven days a part of the reports is still missing.
- **Outcomes and the forecasts of six methods**: A fictitious growth rate, forecasts of six methods made one month ahead, standard deviations of three of them, a recession indicator and two series of recession probabilities. Made for the evaluation pages.
- **Forecasts of the same date made one to eight quarters before**: Each row is a target date of a fictitious series; h1 is the forecast made one quarter before, h8 the one made eight quarters before.
- **Energy transition of a fictitious country**: Sixty simulated years, 1965 to 2024: output, energy, emissions, shares of three sources, capacity and unit cost of a new technology, and an index of water stress. Made for the foresight pages.
- **Monthly series of a fictitious economy**: Eight simulated monthly series, 2000 to 2024: exchange rate, oil price, activity, shares, inflation, interest, uncertainty, debt.
- **UK prices and interest rates**: Real data. Six quarterly series of Johansen and Juselius (1992), 1972 to 1987.
- **UK road casualties**: Real data. Monthly casualties, 1969 to 1984; the seat belt law began in February 1983 (Harvey and Durbin 1986).

## Compared with other programs

[docs/checks.csv](docs/checks.csv) lists the comparisons with R and Python packages on the same data, with a remark where small differences remain. The same table is shown on the page "Methods and references".

## Run it on your computer

Python 3.11 or later:

```
pip install -r requirements.txt
streamlit run app.py --server.address localhost
```

The app opens at http://localhost:8501. With `--server.address localhost` only your own computer can open it.

## Deploy it on Streamlit Community Cloud

1. Put the folder in a GitHub repository, sign in at https://share.streamlit.io with GitHub and choose **Create app**.
2. Choose the repository, branch `main`, main file `app.py`.
3. Press **Deploy**. `requirements.txt` installs the Python packages, and `packages.txt` installs the browser and the fonts for the image export.

Uploaded data stay in the memory of the session. Only SPSS and R files pass through a temporary file, which is deleted after reading. Networks, long searches and Bayesian models are faster on your own computer than on the free cloud.

## Tests

```
python tests/calc.py ets dllstm fsaxes    # pages on their examples
python tests/calc.py FAM:lin1             # a whole family
```

## Citation

Roudane, M. (2026). *Forecast Studio: forecasting of time series* [Computer software]. https://github.com/merwanroudane/forecaststudio
