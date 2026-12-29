# All 313 pages

The last column names other programs with the same method.

## 1. Before forecasting

Everything to look at before a model is chosen: the plan, the series, its order of integration, season, memory, nonlinearity and predictors.


**Start here**

| Page | What it offers | Also in |
|---|---|---|
| Plan of the forecast | Purpose, cost of the errors, horizon, test and criteria, before any model |  |
| All checks at once | Trend, unit root, season, memory, variance, nonlinearity, breaks, outliers, distribution: found or not, and what to do |  |
| Which method suits this series? | Matches the features of the series, your needs and all methods |  |
| Compare many methods | One button: every kind of method on the same past dates, ranking, tests, combinations and the final forecast |  |

**Look at the series**

| Page | What it offers | Also in |
|---|---|---|
| Explore the series | Levels, distribution, correlograms, spectrum, moving moments, seasonality, co-movement |  |
| Autocorrelations | ACF and PACF, robust to outliers or to a changing variance, thirty joint tests, ARMA orders, two series, maps over time |  |
| Levels or logs, linear or not | Kobayashi-McAleer, Tsay, Keenan, Teräsvirta, Harvey-Leybourne-Xiao, BDS |  |
| Features of the series | Thirty numbers that describe a series, a map of all series, and what follows |  |
| Can it be forecast? | Predictability, useful horizon, variance ratios, entropies |  |

**Season, trend and cycle**

| Page | What it offers | Also in |
|---|---|---|
| Season | Six tests, strength, additive or multiplicative, drifting or fixed, several seasons, unknown lengths |  |
| Decomposition | Twelve ways to split a series: classical, STL, MSTL, SSA, EMD, EEMD, CEEMDAN, VMD, empirical wavelets, MODWT, filters |  |
| Trend and cycle | Hodrick-Prescott, Hamilton, Baxter-King, Christiano-Fitzgerald, Beveridge-Nelson, loess |  |
| Turning and inflection points | Peaks, troughs, phases, inflections, change points, Mann-Kendall trend |  |
| Wavelet power | Scalogram, global spectrum, bands over time, synchrosqueezed transform, dominant cycle, surface |  |
| Variance and correlation by scale | Decomposition, variance, change of variance, correlation, leads and lags, multiple and local versions, regression |  |
| Denoising and packets | Eleven threshold rules compared, noise left, energy of equal bands of frequency |  |

**Order of integration**

| Page | What it offers | Also in |
|---|---|---|
| Classical tests | ADF, DF-GLS, Phillips-Perron, Ng-Perron, KPSS, LM, variance ratios, order of integration |  |
| Trend and trend break | Is there a trend, does it break? Valid for stationary and unit-root noise |  |
| Structural breaks | One to five breaks: Zivot-Andrews, Perron, Lee-Strazicich, Narayan-Popp, Kapetanios, GLS tests |  |
| Fourier and wavelets | Smooth breaks with integer, fractional, double or cumulative frequencies; wavelet tests |  |
| Nonlinear adjustment | KSS, Kruse, Sollis, TAR and M-TAR, smooth transitions of the trend |  |
| Unit root with a threshold | Caner and Hansen with a bootstrap, a unit root in one regime only, bands without adjustment, Seo, threshold ARMA |  |
| Quantiles | Koenker-Xiao, ESTAR and Fourier versions, with persistence at each quantile |  |
| Non-normal errors, covariates | RALS versions of ADF, LM, Fourier and KSS tests, and covariate-augmented ADF |  |
| Changing volatility | Wild bootstrap, Beare, Boswijk-Zu, trend-GARCH, breaks in the variance |  |
| Bounds and bootstrap union | Series that cannot leave a range, and the union of four tests |  |
| Seasonal unit roots | HEGY for any season length, Canova-Hansen |  |
| Long memory | Fractional integration, rescaled range, true or spurious memory |  |
| Order two and higher | Dickey-Pantula, Hasza-Fuller, Sen-Dickey |  |
| Adaptive lasso | Unit-root test from the lasso path, with a wild bootstrap |  |
| Changes in persistence | From stationary to a unit root and back: ratio tests, patterns and dates |  |

**Nonlinearity, chaos and bubbles**

| Page | What it offers | Also in |
|---|---|---|
| Nonlinearity tests | Forty tests before any nonlinear model: threshold, smooth transition, neglected nonlinearity, dependence, time reversal, with bootstrap, windows and pictures |  |
| Chaos, noise or cycle | 0-1 test, correlation dimension, Lyapunov exponent, recurrence plot, surrogates |  |
| Explosive episodes | Phillips, Shi and Yu tests, dates of the episodes, bootstrap |  |
| Other tests for bubbles | CUSUM and CUSUM of squares, random roots (SSU, GSSU), unions, locally best invariant test, quantile unit root |  |
| Dates and speed of a bubble | Eight dating methods side by side, from regime models to the reversed series; explosive root, interval, time to double |  |
| Real-time monitoring | Ten rules that watch a market period by period: Phillips-Shi, Kurozumi, FLUC, CUSUM, LBI, quantiles |  |

**Predictors**

| Page | What it offers | Also in |
|---|---|---|
| Leading series | Which predictors move first: filtered cross-correlations, Granger, mutual information, gain on past dates |  |
| Choosing the regressors | Sixteen methods from best subset to lasso, OCMT, Bayesian averaging and stability selection, extreme bounds, honest inference, forecasts |  |
| General-to-specific modelling | Search over all paths, terminal models, how solid each term is, log-variance equation |  |
| Relative importance | Eight ways to divide the R², dominance, unique and common parts, bootstrap ranks, over time, by quantile, for forecasts, random forest |  |
| Wavelet coherence | Coherence with phase arrows, cross spectrum, lead and lag, signed, causal, partial and multiple versions |  |

**Test design**

| Page | What it offers | Also in |
|---|---|---|
| Design of the test period | Dates, windows, power of the comparison, single split against many, leaks from the future |  |

## 2. Problems and solutions

Find the problem, measure it, then compare two ways in the test period: treat the series, or keep it as it is and use a model that contains the problem.


**All problems**

| Page | What it offers | Also in |
|---|---|---|
| All problems of the series | What is wrong, in which order to handle it, one button to treat everything, and the comparison with models that contain it |  |

**One by one**

| Page | What it offers | Also in |
|---|---|---|
| Season: adjust or model | Indices, STL, seasonal difference against ETS, seasonal ARIMA, structural model, Prophet |  |
| Trend: remove or model | Line, curve, broken line, filters, differences against drift, Holt, theta, ARIMA, structural model |  |
| Outliers: correct or resist | Chen-Liu, IQR, Hampel, winsorising against heavy tails, Huber and median losses; artificial outliers |  |
| Breaks: shorten, correct or adapt | Sample after the break, windows, jump correction, differences against changing coefficients, switching, averaging |  |
| Variance: transform or model | Logarithm, Box-Cox, windows against GARCH, stochastic volatility, score-driven models |  |
| Missing values: fill or filter | Six ways to fill, tested on hidden values, and their effect on the forecast |  |
| Zeros and intermittent demand | Class of the demand, tests of the zeros, Croston family, counts, learners |  |
| Short samples | Error of ten methods by length of the sample: which one needs how much past |  |
| Predictors: spurious or redundant | Common trends, collinearity, VIF, condition number; selection and components against shrinkage |  |

**Tools**

| Page | What it offers | Also in |
|---|---|---|
| Transformations | Logs, growth rates, normalization, standardization, arcsine, inverse hyperbolic sine, logit, Box-Cox, indexes: create, compare and test them |  |
| Missing values | Map of the gaps, six ways to fill them, and which one recovers hidden values best |  |
| Outliers and level shifts | Chen-Liu detection, Hampel filter, extreme studentised deviates, the adjusted series |  |
| Structural breaks | Several breaks in the coefficients and in the variance: tests, number, dates with intervals, regimes |  |
| Indicator saturation | Outliers, level shifts, broken trends and changes of a coefficient found by themselves |  |
| Parameter paths in unstable environments | The path of every parameter in regressions, local projections, instrument and weak-instrument equations, with bands, dates compared and tests |  |

## 3. Traditional linear models

The benchmarks and the classical linear models of econometrics.


**Benchmarks**

| Page | What it offers | Also in |
|---|---|---|
| Mean of the past | The average of all past values; the right answer for a series without memory or trend | forecast, statsforecast |
| Naive: last value | Tomorrow equals today: the benchmark of every forecasting study | forecast::rwf, statsforecast |
| Seasonal naive | The value of the same season of last year | forecast::snaive, statsforecast |
| Random walk with drift | The last value plus the average change of the past | forecast::rwf(drift = TRUE) |
| Moving average | The mean of the last periods, with equal or rising weights, or of the same season | statsforecast::WindowAverage, SeasonalWindowAverage; smooth::sma |

**Regression and smoothing**

| Page | What it offers | Also in |
|---|---|---|
| Regression on trend and season | Trend of any degree, seasonal dummies or Fourier terms, changes of slope, autocorrelated errors | forecast::tslm; statsmodels |
| Simple exponential smoothing | A level that follows the series; recent values weigh more | forecast::ses; statsforecast; Stata tssmooth exponential |
| Holt linear trend, damped or not | Level and slope that adapt; the damped form is hard to beat at longer horizons | forecast::holt; statsforecast; Stata tssmooth hwinters |
| Holt-Winters | Level, slope and season, additive or multiplicative, damped or not | forecast::hw; statsforecast; Stata tssmooth shwinters |
| Decomposition, then forecast | Take the season out, forecast the rest with any model, repeat the last season | forecast::stlf, mstl; statsmodels; statsforecast::MSTL |

**ARIMA family**

| Page | What it offers | Also in |
|---|---|---|
| Autoregression AR(p) | Own lags only, with six ways to estimate them | stats::ar; statsmodels AutoReg; FitAR |
| ARMA | Autoregressive moving average of a stationary series | stats::arima; statsmodels; Stata arima |
| ARIMA with chosen orders | Differences, autoregression and moving average, orders set by the reader | stats::arima, forecast::Arima; statsmodels; Stata arima |
| Seasonal ARIMA with chosen orders | The airline model and all its relatives | forecast::Arima; statsmodels SARIMAX; Stata arima, sarima() |
| Automatic ARIMA | Unit root tests choose the differences, an information criterion chooses the orders | forecast::auto.arima; pmdarima; statsforecast::AutoARIMA |
| Subset ARIMA | Only the lags that matter | stats::arima(fixed); FitAR; Stata arima, ar(1 12) |

**With predictors**

| Page | What it offers | Also in |
|---|---|---|
| Regression with ARIMA errors (ARIMAX) | Predictors with an ARIMA model for what they leave | forecast::auto.arima(xreg); statsmodels SARIMAX; Stata arima |
| Dynamic harmonic regression | Fourier terms for one or several long seasons, ARIMA for the rest | forecast::auto.arima(xreg = fourier()) |
| Distributed lags: free, Almon, Koyck | The effect of a predictor spread over several periods | dLagM; Stata |
| Autoregressive distributed lags for forecasting | Own lags and lags of other series; each lag length chosen by the criterion | dynlm, ARDL; statsmodels ARDL; Stata ardl |
| Transfer function (Box-Jenkins) | Dynamic response with few coefficients, ARIMA noise | TSA::arimax, MTS::tfm; SAS ARIMA; EViews |

**Several series**

| Page | What it offers | Also in |
|---|---|---|
| Vector autoregression | Every series explains every other one; all are forecast together | vars; statsmodels VAR; Stata var |
| Error correction, single equation | Short-run changes with a pull to the long-run relation | ecm; statsmodels; Stata |

## 4. Traditional nonlinear models

Growth curves, thresholds, smooth transitions, changing variance and counts.


**Growth and diffusion**

| Page | What it offers | Also in |
|---|---|---|
| Growth curves | Logistic, Gompertz, Bertalanffy, Richards, Weibull and other curves with saturation | growthcurver, drc; scipy |
| Bass diffusion | Innovators and imitators; the peak and the end of the diffusion | diffusion |
| Grey models GM(1,1) and relatives | Exponential growth estimated from accumulated sums; works with very few observations | greyforecasting; grey |

**Nonlinear dynamics**

| Page | What it offers | Also in |
|---|---|---|
| Threshold autoregression (SETAR) | Different autoregressions below and above a threshold | tsDyn::setar, TAR; Stata threshold |
| Smooth transition autoregression (STAR) | Two autoregressions joined by a smooth weight | tsDyn::star, RSTAR; Stata |
| Exponential autoregression (EXPAR) | Coefficients that depend on the size of the last value; amplitude-dependent cycles | EXPAR |
| Bilinear model | Products of past values and past errors; sudden bursts | – |
| Kernel autoregression | The next value is the average of what followed similar pasts | np, tsDyn, NTS |

**Changing variance**

| Page | What it offers | Also in |
|---|---|---|
| ARMA with GARCH errors | Forecast of the series with bands that widen and shrink with volatility; fourteen variance models | rugarch, fGarch; arch; Stata arch |
| EWMA volatility (RiskMetrics) | The variance is an average of past squares with weights that fade | rugarch (iGARCH), qrmtools |

**Demand with zeros**

| Page | What it offers | Also in |
|---|---|---|
| Intermittent demand: Croston, SBA, TSB, ADIDA, iMAPA | Series with many zeros: size and interval of demand smoothed apart | tsintermittent; statsforecast; smooth |

## 5. Competition winners

The methods that did best in the M competitions.


**Theta and its relatives**

| Page | What it offers | Also in |
|---|---|---|
| Theta method | Winner of the M3 competition: smoothing with half of the trend | forecast::thetaf, forecTheta::stm; statsforecast::Theta |
| Optimised Theta | θ is estimated together with the smoothing weight | forecTheta::otm; statsforecast::OptimizedTheta |
| Dynamic Theta | The line is updated with every new value | forecTheta::dstm; statsforecast::DynamicTheta |
| Dynamic optimised Theta | Line updated through time and θ estimated: the strongest of the Theta models in the M3 data | forecTheta::dotm; statsforecast::DynamicOptimizedTheta |
| 4Theta | Eight Theta models with additive or multiplicative joins and straight or exponential trends; fifth in the M4 competition | M4-methods: 4Theta method.R |

**M3 and M4**

| Page | What it offers | Also in |
|---|---|---|
| Comb: smoothing, Holt and damped | Average of three smoothing methods on the seasonally adjusted series; a benchmark since M1 | M4 benchmark Comb |
| Card | Calibrated average of Rho and Delta: among the best simple methods of M4 | M4-methods: 238 doornik (Ox) |
| Cardt | Card with a third method, a moving average model with half of the trend | CATS, OxMetrics |
| Delta | Cautious growth rates that ignore up to three breaks | part of Card |
| Rho | Adaptive first-order autoregression with a unit root when the data are close to one | part of Card |
| SCUM: median of four univariate models | Median of ETS, complex smoothing, ARIMA and dynamic optimised Theta; sixth in M4 | M4-methods; greybox, smooth |
| Median of nine statistical methods | A broad pool of simple methods with a robust average, as several leading entries of M4 | M4-methods; forecastHybrid |
| Weights by rolling accuracy (GROEC) | Generalised rolling origin evaluation decides the weights of ARIMA, ETS and Theta; fourth in M4 | M4-methods: 069 jafiorucci |
| FFORMA: weights from the features of the series | Boosting reads the features of a series and gives each method its weight |  |
| ES-RNN: smoothing inside a network | Level and season by exponential smoothing, trend by a recurrent network, all estimated together | ESRNN, neuralforecast |

## 6. Advanced linear models

State space, long memory, Bayesian and large systems, changing coefficients.


**State space**

| Page | What it offers | Also in |
|---|---|---|
| ETS: all exponential smoothing models | Thirty state space models of error, trend and season; the best one is chosen by an information criterion | forecast::ets; smooth::es; statsforecast::AutoETS; statsmodels |
| Complex exponential smoothing | Level and an information potential in one complex number; covers stationary and trending series | smooth::ces, auto.ces; statsforecast::AutoCES |
| TBATS | Box-Cox, damped trend, ARMA errors and trigonometric seasons of any length | forecast::tbats; statsforecast::AutoTBATS; tbats |
| Structural time series (unobserved components) | Trend, season, cycle and predictors that change through time, by the Kalman filter | stats::StructTS, KFAS; statsmodels UnobservedComponents; Stata ucm; STAMP |
| Bayesian structural time series | Structural model with spike-and-slab choice among many predictors | bsts, CausalImpact; TensorFlow Probability |
| Prophet | The model of Facebook: a trend that changes direction, seasons as Fourier terms, events and predictors | prophet (Python and R) |

**Memory and changing coefficients**

| Page | What it offers | Also in |
|---|---|---|
| ARFIMA: long memory | Fractional differences: shocks die out slowly | forecast::arfima, arfima, fracdiff; Stata arfima |
| Regression with changing coefficients (TVP) | Every coefficient is a random walk; the variance follows too | tvReg, dlm, bvarsv; dma |
| Dynamic model averaging and selection | All combinations of predictors, each with changing coefficients, and weights that change through time | eDMA, fDMA |

**Systems**

| Page | What it offers | Also in |
|---|---|---|
| Bayesian VAR | VAR with a Minnesota prior whose strength is learned from the data; allows many series | BVAR, bvartools, BVARverse; Stata bayes: var |
| Vector error correction | Short-run dynamics with long-run relations that hold | vars, tsDyn, urca; statsmodels VECM; Stata vec |
| Factor models: diffusion index, FAVAR | A few factors summarise many predictors | dfms, BOJ codes; statsmodels DynamicFactor |

## 7. Advanced nonlinear models

Regimes, score-driven models, functional coefficients, advanced volatility and changing systems.


**Regimes and shapes**

| Page | What it offers | Also in |
|---|---|---|
| Markov switching autoregression | Hidden regimes with their own mean, persistence or variance | MSwM, tsDyn; statsmodels MarkovAutoregression; Stata mswitch |
| Functional coefficient autoregression | Coefficients that are smooth functions of a past value | NTS |
| Additive autoregression | A smooth curve for the effect of each lag | tsDyn::aar, mgcv |
| Quantile autoregression | Each quantile of each horizon has its own equation: no assumption about the shape of the distribution | quantreg, qrcm; statsmodels QuantReg |

**Score-driven, counts, diffusions**

| Page | What it offers | Also in |
|---|---|---|
| Score-driven t model (GAS) | Level and volatility follow the score of a t density: outliers have a limited effect | GAS, gasmodel; Beta-t-EGARCH; PyFlux |
| Count series: INGARCH, INAR | Whole numbers: accidents, patents, failures, cases | tscount, spINAR; Stata |
| Diffusion models: Brownian, Ornstein-Uhlenbeck, CIR, jumps | Continuous-time processes for prices, interest rates and commodities | yuima, sde, Sim.DiffProc |

**Volatility**

| Page | What it offers | Also in |
|---|---|---|
| HAR: heterogeneous autoregression of volatility | Realised variance explained by its daily, weekly and monthly averages | HARModel, highfrequency; arch |
| Stochastic volatility | The log variance is an autoregression with its own shocks | stochvol |
| Switching GARCH, two regimes | A calm and a turbulent regime, each with its own GARCH | MSGARCH |
| Value at risk and expected shortfall | 13 methods, tests of coverage, clusters and shortfall, joint loss, several periods |  |

**Systems**

| Page | What it offers | Also in |
|---|---|---|
| VAR with changing coefficients and stochastic volatility | All coefficients, links and volatilities drift | bvarsv, shrinkTVP; MATLAB codes of Primiceri |
| Threshold VAR | Two VARs; a threshold on one series decides which one holds | tsDyn::TVAR |

**Bubbles**

| Page | What it offers | Also in |
|---|---|---|
| Log-periodic power law (LPPLS) | Growth faster than exponential with oscillations that accelerate towards a critical time | lppls (Python), bubble |

## 8. Machine learning

Learners on lagged values. Every option is ready; one button runs the forecast.


**Shrinkage and components**

| Page | What it offers | Also in |
|---|---|---|
| Ridge regression | Linear regression on many lags with shrinkage | glmnet, scikit-learn |
| Lasso family | Shrinks and drops lags and predictors | glmnet, HDeconometrics; Stata lasso |
| Bayesian shrinkage regression | The strength of the shrinkage is learned from the data | scikit-learn, monomvn |
| Robust regression on lags | Outliers get a small weight, without being removed | MASS::rlm, quantreg; scikit-learn |
| Componentwise L2 boosting | Adds one predictor at a time, a little each time | mboost, glmboost |
| Complete subset regressions | The mean of all regressions with k predictors | HDeconometrics::csr |
| PLS, principal components and scaled PCA | A few combinations of all predictors | pls; scikit-learn |

**Neighbours and kernels**

| Page | What it offers | Also in |
|---|---|---|
| Nearest neighbours | Finds the moments of the past that look like today | tsfknn; scikit-learn |
| Support vector regression | Errors inside a tube cost nothing; kernels make it nonlinear | e1071, kernlab; scikit-learn |
| Gaussian process on lags | A distribution over functions, with its own uncertainty | kernlab, GPfit; scikit-learn |

**Trees and forests**

| Page | What it offers | Also in |
|---|---|---|
| Regression tree (CART) | Splits the past into groups with simple rules | rpart; scikit-learn |
| Model tree (M5, Cubist type) | A tree with a regression line in each leaf | Cubist, RWeka::M5P |
| Bagging | The mean of learners on resampled rows | ipred; scikit-learn |
| Random forest, quantile forest | Many deep trees on resampled rows and predictors | ranger, quantregForest; scikit-learn |
| Extremely randomised trees | Trees with random cut points | ranger (extratrees); scikit-learn |
| Bayesian additive regression trees | A sum of small trees with priors, and intervals of its own | BART, dbarts |

**Boosting**

| Page | What it offers | Also in |
|---|---|---|
| AdaBoost | Gives more weight to the rows with large errors | adabag; scikit-learn |
| Gradient boosting | Trees one after the other, each on the errors that are left | gbm; scikit-learn |
| Histogram gradient boosting | Boosting on binned values: fast for long series | scikit-learn |
| XGBoost | Regularised boosting, winner of many contests | xgboost |
| LightGBM | Trees grown leaf by leaf; the method behind the best entries of M5 | lightgbm |
| CatBoost | Symmetric trees with ordered boosting | catboost |
| NGBoost: boosting of a distribution | Boosts the mean and the spread together | ngboost |

**Curves, rules and formulas**

| Page | What it offers | Also in |
|---|---|---|
| MARS: adaptive splines | Broken lines whose corners are found by the data | earth; pyearth |
| Additive model with splines (GAM) | A smooth curve for each predictor | mgcv; pygam |
| Projection pursuit regression | Smooth functions of a few combinations of the lags | stats::ppr |
| RuleFit | Rules from trees, chosen by the lasso | pre; imodels |
| Genetic programming (symbolic regression) | Looks for a formula by evolution | gplearn, rgp |

**Fast networks**

| Page | What it offers | Also in |
|---|---|---|
| Neural network autoregression (NNAR, MLP) | Small feed-forward networks on lags, averaged | forecast::nnetar, nnfor::mlp |
| Extreme learning machines, RVFL | A random hidden layer; only the output is estimated | nnfor::elm, elmNNRcpp |
| Radial basis and regression networks | Similarity to typical situations | RSNNS, tsfgrnn |
| Echo state network (reservoir) | A fixed random recurrent network; only the output is estimated | echos, reservoirnet |
| GMDH polynomial network | Quadratic functions of pairs, layer after layer, kept by their errors on held-out rows | GMDH, gmdh |

**Automatic**

| Page | What it offers | Also in |
|---|---|---|
| Automatic search: AI in one button | All learners and networks, tuning by itself, a stack of the best, honest test |  |

## 9. Deep learning

Neural networks for sequences, with all their variants.


**Feed-forward**

| Page | What it offers | Also in |
|---|---|---|
| Multilayer perceptron | A feed-forward network on the window | nnfor; neuralforecast MLP; torch |
| N-BEATS | Blocks that explain the past, pass on the rest and add up their forecasts | neuralforecast, darts |
| N-HiTS | N-BEATS with several resolutions and interpolation | neuralforecast, darts |
| TiDE | Dense encoder and decoder that use the known future of the predictors | darts, neuralforecast |
| Mixing networks | Mixes periods and inputs in turn, without attention | neuralforecast |
| Kolmogorov-Arnold network | Learns a function on every edge instead of a weight | pykan, neuralforecast KAN |

**Recurrent**

| Page | What it offers | Also in |
|---|---|---|
| Recurrent network | The hidden state carries the past from period to period | neuralforecast RNN, DilatedRNN; keras |
| LSTM and its variants | Gates decide what the memory keeps, forgets and shows | keras, neuralforecast LSTM, wavelet LSTM packages |
| GRU and its variants | Two gates instead of three: fewer weights than the LSTM | keras, neuralforecast GRU |
| xLSTM | The LSTM with exponential gates and a matrix memory | xlstm, neuralforecast xLSTM |
| Encoder and decoder | One network reads the past, another writes the future | darts BlockRNN, gluonts MQRNN |
| DeepAR and deep state space | A recurrent network that gives a distribution and simulates the future | gluonts, neuralforecast DeepAR, pytorch-forecasting |

**Convolutional**

| Page | What it offers | Also in |
|---|---|---|
| Convolutional network | Filters look for short patterns wherever they occur | tsai, gluonts MQCNN |
| Temporal convolutional network | Dilated causal convolutions: a long memory without recursion | neuralforecast TCN, darts |
| WaveNet | Gated dilated convolutions with skip links | gluonts WaveNet |
| SCINet | Splits the window into even and odd periods, again and again | SCINet |
| TimesNet and ModernTCN | Finds the main periods and reads the window as a picture | neuralforecast TimesNet |

**Attention and transformers**

| Page | What it offers | Also in |
|---|---|---|
| Transformer and its variants | Attention: every period looks at all others | neuralforecast VanillaTransformer, darts |
| Informer | Only the most informative queries attend; layers shrink the window | neuralforecast Informer |
| Transformers with decomposition | Trend and season are split inside the network | neuralforecast Autoformer, FEDformer |
| PatchTST | Pieces of the window are the words of a transformer | neuralforecast PatchTST, tsai |
| Transformers across series | Attention between the target and its predictors | neuralforecast iTransformer, TimeXer |
| Temporal fusion transformer | Chooses its inputs, gates what is not needed, and shows its attention | neuralforecast TFT, pytorch-forecasting, darts |

**Linear and frequency**

| Page | What it offers | Also in |
|---|---|---|
| Linear networks | One layer without any nonlinearity | neuralforecast DLinear, NLinear |
| Networks in the frequency domain | Learns on the spectrum of the window | Codes of the authors |

**State space and continuous time**

| Page | What it offers | Also in |
|---|---|---|
| State space networks | A linear system with learned, input-dependent dynamics | mamba-ssm, S4 |
| Networks in continuous time | The state moves by a differential equation or a linear operator | torchdiffeq, ncps |

**Generative and Bayesian**

| Page | What it offers | Also in |
|---|---|---|
| Generative networks | Learns to draw whole future paths | gluonts, TimeGrad, tsdiff |
| Bayesian deep learning | Uncertainty about the weights and about the future, apart | torch-uncertainty, blitz, laplace-torch |

## 10. Fuzzy time series and neuro-fuzzy

Fuzzy sets, relations and rules: the ordinary methods, richer sets, rules that learn, fuzzy regression, and hybrids with econometrics and artificial intelligence.


**Before the model**

| Page | What it offers | Also in |
|---|---|---|
| Checks before a fuzzy model | What to describe, 12 kinds of intervals, number of sets, order, stability, all methods compared |  |

**First generation**

| Page | What it offers | Also in |
|---|---|---|
| Song and Chissom: fuzzy relation | The first fuzzy time series: one relation matrix joins all sets | pyFTS |
| Chen: groups of fuzzy relations | The classic of fuzzy time series: all consequences of a set weigh the same | pyFTS, AnalyzeTS |
| Changes in a window: Hwang, Chen and Lee; Abbasov and Mamedova | The next change is like the present one, as far as the window supports it | pyFTS, AnalyzeTS |
| Chen and Hsu: denser intervals, quarter points | Busy intervals are split; the forecast is the quarter, the middle or three quarters of the next interval | AnalyzeTS |
| Singh: computational method | The value inside the next interval comes from the last differences of the series | AnalyzeTS |

**Weights and direction**

| Page | What it offers | Also in |
|---|---|---|
| Yu: later relations weigh more | Repeated consequences are kept and recent ones weigh more | pyFTS |
| Cheng: trend-weighted relations | Rises, falls and stays are counted apart; the longer a direction lasts, the more it weighs | pyFTS |
| Efendi and Ismail: weights by frequency | Each consequence weighs as often as it came | pyFTS |
| Sadaei: exponential weights | The weight of a case falls with its age at a fixed rate | pyFTS |
| Huarng: heuristic direction | Only consequences in the direction of the last change count; the length of the intervals comes from the data | pyFTS |

**Probabilities and chains**

| Page | What it offers | Also in |
|---|---|---|
| Probabilistic weighted fuzzy time series | Rules carry probabilities, so the forecast is a whole distribution | pyFTS |
| Fuzzy Markov chain | Moves between the sets follow a Markov chain | pyFTS |

**High order, season, predictors**

| Page | What it offers | Also in |
|---|---|---|
| High-order fuzzy time series | Rules look at several past sets at once | pyFTS |
| Seasonal fuzzy time series | Each season has its own rules | pyFTS |
| Fuzzy time series with predictors | Two or more factors: rules join the sets of the target with those of other series | pyFTS |

**Rules that change**

| Page | What it offers | Also in |
|---|---|---|
| Time-variant fuzzy time series | Rules are learned again from a moving window | pyFTS |
| Nonstationary fuzzy sets | The sets move and widen when the rules start to fail | pyFTS |

**Intervals and ensembles**

| Page | What it offers | Also in |
|---|---|---|
| Fuzzy clusters of patterns | No intervals: past patterns form fuzzy clusters, and each cluster tells what follows | pyFTS, fclust |
| Intervals found by a swarm or by evolution | The borders of the intervals are searched so that the rules forecast best | pyFTS (hyperparam) |
| Ensemble of fuzzy time series | Many fuzzy models with other intervals and rules answer together | pyFTS (ensemble) |

**Richer fuzzy sets**

| Page | What it offers | Also in |
|---|---|---|
| Intuitionistic fuzzy time series | Each value belongs, does not belong, and leaves some doubt |  |
| Hesitant fuzzy time series | Several ways to build the sets, each with its own degree, joined by an operator |  |
| Picture fuzzy time series | Yes, neutral, no and refusal |  |
| Neutrosophic time series | Truth, indeterminacy and falsity are independent grades |  |
| Type-2 fuzzy time series | The memberships themselves are uncertain, so the rules answer with an interval |  |

**Fuzzy regression**

| Page | What it offers | Also in |
|---|---|---|
| Fuzzy regression on trend, season and lags | Coefficients are fuzzy numbers, so the forecast is a band of what is possible | fuzzyreg |
| Fuzzy ARIMA | The coefficients of an ARIMA model become fuzzy numbers |  |

**Neuro-fuzzy and rule learning**

| Page | What it offers | Also in |
|---|---|---|
| Wang and Mendel: rules read off the data | Every case of the past becomes an “if … then” rule | frbs |
| Takagi and Sugeno rules from clusters | Clusters give the premises, regressions the conclusions | frbs, MATLAB genfis |
| ANFIS: adaptive neuro-fuzzy inference | A network that learns the shape of the fuzzy sets and the conclusions of the rules | MATLAB anfis, frbs |
| Interval type-2 neuro-fuzzy system | ANFIS whose memberships are bands | MATLAB Fuzzy Logic Toolbox |
| Neo-fuzzy neuron | Each input has its own fuzzy curve; the effects add up |  |
| Local linear neuro-fuzzy tree (LOLIMOT) | Splits the input space where the error is largest and puts a linear model in each part | MATLAB LMN-Tool |
| Evolving fuzzy systems (eTS, DENFIS) | Rules are born and updated as the data arrive | frbs (DENFIS) |
| Fuzzy regression functions | No rules: one regression for each fuzzy cluster, with the membership as an input |  |
| Fuzzy cognitive maps | Fuzzy sets are concepts that influence each other through causal weights | pyFTS |

**Fuzzy hybrids**

| Page | What it offers | Also in |
|---|---|---|
| Fuzzy time series with networks and learners | A network, an LSTM or trees take the place of the table of relations |  |
| Econometric model with fuzzy rules | A model of econometrics for the regular part, fuzzy rules or fuzzy time series for the rest |  |
| Decompose, forecast with fuzzy rules, add | Any decomposition with fuzzy learners, such as wavelets with ANFIS or CEEMDAN with fuzzy time series |  |

## 11. Foundation models

Models that were trained on many series before they see yours.


**Ready-made models**

| Page | What it offers | Also in |
|---|---|---|
| Chronos family | Language-type models trained on many series: Chronos-T5, Chronos-Bolt, Chronos-2 | chronos-forecasting; AutoGluon |
| TimesFM | Decoder on pieces of the series, trained by Google | timesfm; BigQuery |
| Large models on another machine | Sundial, Timer, TiRex, Toto, FlowState, Chronos-2, TimeGPT or any model: program, file, full evaluation |  |
| Which foundation model? | Size, memory, licence, what fits now, when they help and when not |  |

## 12. Hybrid models

Econometrics and artificial intelligence joined in one forecast.


**Build your own**

| Page | What it offers | Also in |
|---|---|---|
| Build your own hybrid | Any econometric model with any learner, joined in six ways | forecastHybrid, nnfor |

**Econometric model and learner**

| Page | What it offers | Also in |
|---|---|---|
| ARIMA with a learner | ARIMA for the linear part, a network or trees for the rest | forecastHybrid |
| Exponential smoothing with a learner | Level, trend and season by smoothing, the rest by a learner | forecastHybrid |
| Prophet with a learner | Prophet for trend, season and events; a network for the short-run memory that Prophet ignores | NeuralProphet |
| Structural model with a learner | Kalman filter for the components, a learner for the rest | – |
| Error correction or ADL with a learner | The long-run relation as an input or first step of a learner | – |

**Volatility and networks**

| Page | What it offers | Also in |
|---|---|---|
| GARCH with a neural network | GARCH variances enter a network that forecasts the variance at each horizon | harlstmgarch, garchai |
| HAR with a learner | The HAR model for the long memory of volatility, a learner for the rest | – |

**Systems and networks**

| Page | What it offers | Also in |
|---|---|---|
| VAR with a learner | A vector autoregression for the linear links between the series, a learner for the rest | – |
| VECM with a learner | The forecast of the VECM becomes an input of the learner, or the learner explains its errors | – |
| Factor model with a learner | Factors gather many predictors; a learner uses the factors and the model's forecast | – |

**Decompose, forecast, add**

| Page | What it offers | Also in |
|---|---|---|
| Decompose, forecast, add | Any decomposition with any learner | forecast::stlm, Rssa, vmdpy |
| Wavelets with a learner | Wavelet-LSTM, wavelet-ARIMA, wavelet-trees | R: WaveletLSTM, WaveletArima, WaveletML, WaveletANN |
| Empirical or variational modes with a learner | CEEMDAN-LSTM, EEMD-SVR, VMD-LSTM and their relatives | R: EMDANNhybrid, eemdTDNN, VMDML; Python: CEEMDAN_LSTM |

## 13. Combination of forecasts

Weights, pools and stacking.


**Combination**

| Page | What it offers | Also in |
|---|---|---|
| Combination of forecasts | 25 ways to weigh several forecasts, tested on past dates |  |
| Pools of distributions | Linear, logarithmic, quantile and beta pools with four kinds of weights |  |
| Stacking | A learner decides how to use the forecasts of other methods |  |

## 14. Types of forecast

Rolling, direct, hierarchical, quantile, event, conditional and more.


**How the forecast is made**

| Page | What it offers | Also in |
|---|---|---|
| Several periods ahead: seven strategies | Recursive, direct, DirRec, MIMO, DIRMO, rectify and their mean, with any learner |  |
| Rolling, recursive and fixed forecasts | All the past, moving windows, a fixed origin and the mean over windows |  |

**What is forecast**

| Page | What it offers | Also in |
|---|---|---|
| Intervals and bands | 13 kinds of interval, conformal prediction, and bands for the whole path |  |
| Quantile forecasts | Each quantile has its own model: regression, lasso, forest, boosting, neighbours |  |
| Probability of an event | Recession, crossing of a level, large fall: 12 models, ROC, reliability, alarms |  |
| Direction and turning points | Up or down: hits, tests of timing, value of the signal, phases |  |
| Extreme values | Peaks over a threshold, block maxima, return levels, extremes within the horizon |  |
| Growth at risk | The whole distribution given today's conditions: quantile at risk, shortfall, term structure |  |

**Aggregation**

| Page | What it offers | Also in |
|---|---|---|
| Hierarchies: forecasts that add up | Bottom-up, top-down, middle-out, OLS, WLS, MinT, learned; also across frequencies |  |
| Several frequencies: THieF, MAPA, ADIDA | Months, quarters and years are forecast together and made to agree |  |

**Conditional**

| Page | What it offers | Also in |
|---|---|---|
| Scenarios of the predictors | What if? Editable scenarios, drivers, goal seeking, plausibility |  |
| Conditional forecasts | Fix the path of some series and forecast the others: exact, soft, by shock |  |
| Judgment and forecast value added | Adjust a forecast by hand, test an expert's past forecasts, correct their bias |  |

**Backwards**

| Page | What it offers | Also in |
|---|---|---|
| Backcasting: a series before its first value | Turned series, regression on longer series, splicing; tested on hidden values |  |

## 15. Nowcasting

The present, before the statistics are published.


**Before the model**

| Page | What it offers | Also in |
|---|---|---|
| Calendar and checks of the data | Ragged edge, delays, link with the target, value of waiting, factors |  |

**All methods, one button**

| Page | What it offers | Also in |
|---|---|---|
| All nowcasting methods, one button | 14 methods, 4 combinations and 2 benchmarks at every date of the calendar |  |

**Regressions and learners**

| Page | What it offers | Also in |
|---|---|---|
| Bridge equations | Indicators to the end of the quarter, then a regression |  |
| MIDAS nowcasts | Beta, Almon, Legendre, steps, unrestricted; AR; sparse-group LASSO |  |
| Machine learning nowcasts | 13 learners on the last known months: penalties, components, trees, networks |  |

**Systems**

| Page | What it offers | Also in |
|---|---|---|
| Dynamic factor model | Factors from monthly and quarterly series, EM algorithm, missing values |  |
| News: why did the nowcast change? | Splits every revision of the nowcast into the surprises of the releases |  |
| Mixed-frequency Bayesian VAR | Latent monthly target, Minnesota prior, Gibbs sampling, whole distribution |  |

**Frequencies**

| Page | What it offers | Also in |
|---|---|---|
| Temporal disaggregation | Chow-Lin, Fernandez, Litterman, Santos Silva-Cardoso, Denton, Boot-Feibes-Lisman |  |

**Late and revised data**

| Page | What it offers | Also in |
|---|---|---|
| Data revisions: news or noise | Bias, news and noise tests, forecasts of the final value |  |
| Reporting delays | Chain ladder for counts that arrive late, bands, check in real time |  |

## 16. Evaluation

Criteria, tests and diagnostics for any forecasts, including your own.


**Point forecasts**

| Page | What it offers | Also in |
|---|---|---|
| Evaluate your own forecasts | All criteria, parts of the error, hard dates, bias, memory and direction |  |
| Compare forecasts: all tests | Diebold-Mariano, Clark-West, Giacomini-White, encompassing, reality check, SPA, Romano-Wolf, confidence set, Murphy |  |
| Is the ranking stable? | Fluctuation test, one-time reversal, CUSUM, influential dates, calm and stormy times |  |
| Are the forecasts rational? | Bias, Mincer-Zarnowitz, efficiency, calibration curves, asymmetric loss, corrections |  |
| Forecasts of one date at several horizons | Error and content by horizon, monotone bounds, revisions, information rigidity |  |

**Distributions and events**

| Page | What it offers | Also in |
|---|---|---|
| Evaluate distributions and intervals | PIT, Knüppel, Berkowitz, coverage, CRPS, log score, tails, recalibration |  |
| Evaluate probabilities of events | Brier, log score, reliability, ROC, precision, alarms, episodes, value for users |  |

**Decisions**

| Page | What it offers | Also in |
|---|---|---|
| What are the forecasts worth? | Direction, sign rule, Sharpe test, certainty equivalent, break-even costs, stock and reserve decisions |  |

## 17. Foresight

The long term, where several futures are possible.


**Scenarios**

| Page | What it offers | Also in |
|---|---|---|
| Scenarios on two axes | Drivers, critical uncertainties, four futures, indicators, signposts |  |
| Scenarios with probabilities and a model | Conditional paths, plausibility, mixture of the scenarios, test of the conditions |  |
| Stress tests | Own shocks, worst case at a given plausibility, reverse stress test, repeated history |  |
| Morphological box and cross-impact balances | All combinations of variants, consistency, end points, sensitivity |  |
| Cross-impact of events | Consistency, joint probabilities of all scenarios, simulation, levers |  |

**System and actors**

| Page | What it offers | Also in |
|---|---|---|
| Structural analysis | MICMAC direct, indirect and potential; DEMATEL; interpretive structural model; sensitivity |  |
| Simulate a system of influences | Kane's cross-impact simulation, fuzzy cognitive map, loops, levers, sensitivity |  |
| Strategies of the actors | MACTOR: power, objectives, agreements, conflicts, change of sides |  |

**Experts**

| Page | What it offers | Also in |
|---|---|---|
| Delphi rounds | Median, consensus, stability, convergence, outliers, concordance |  |
| Distributions from experts | Fits, linear and logarithmic pools, test on known questions (Cooke), influence of each expert |  |
| Reference class forecast | Outside view for plans: overruns of similar projects, uplift, bias tests |  |

**Signals and consequences**

| Page | What it offers | Also in |
|---|---|---|
| Horizon scanning and early signs | STEEP map, radar, wild cards, weak signals, robust ranks, limits for warnings |  |
| Early warnings of a turn | Rising memory and variance, skewness, spectrum; simulated tests, all settings |  |
| Futures wheel | Consequences of consequences, probabilities along the chains, chances and risks |  |
| Trend impact analysis | Trend without surprises, events with probability, delay and effect, simulation |  |

**Long-run projections**

| Page | What it offers | Also in |
|---|---|---|
| Cones for the next decades | Low-frequency (Müller-Watson), bootstrap, autoregression; ranges checked on the past |  |
| Long-run growth | Capital, people, skills and productivity; scenarios, contributions, uncertainty, sensitivity |  |
| Population by age | Cohort-component projection, pyramids, dependency, dividend, momentum, variants |  |
| Technological substitution | Fisher-Pry, logit curves of all shares, Lotka-Volterra, dates of crossing, check on the past |  |
| Learning curves | Wright, Moore, Goddard, Nordhaus; learning rate, honest ranges, break-even, check on the past |  |

**Decisions**

| Page | What it offers | Also in |
|---|---|---|
| Backcasting from a goal | Way back from the goal, milestones, speed against the past, delay, wedges of measures |  |
| Robust decisions over the scenarios | Regret, worst case, Hurwicz, satisficing, break-even probabilities, value of information |  |
