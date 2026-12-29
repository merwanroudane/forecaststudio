"""The families, their order and their pages: from the first look at the series to foresight."""
import importlib
from engine.fc import METHODS
from engine import smooth, theta, smooth2, linear, nlar, advlin, more, mlf, dl, found, nfuzzy, hybrid, fuzzy, fuzzy2  # noqa: F401
from . import frame
from .page import PAGES

for m in METHODS.values():
    frame.build(m)
for _n in ("tspages", "prep", "problems", "race", "comb", "types_", "typesb", "typesc", "typesd", "fuzl", "nowc", "evalu", "foresight", "foresight3", "foresight2", "auto"):
    try:
        importlib.import_module("views." + _n)
    except ModuleNotFoundError as e:
        if e.name != "views." + _n:
            raise
# key, name, icon, description, groups
PLAN = [
    ("prep", "1. Before forecasting", "fact_check", "Everything to look at before a model is chosen: the plan, the series, its order of integration, season, memory, nonlinearity and predictors.", [
        ("Start here", "plan allchecks which race"),
        ("Look at the series", "explore acf form feats fcable"),
        ("Season, trend and cycle", "seasonp decomp cycle turning wpow wmod wden"),
        ("Order of integration", "urclassic urtrend urbreak urfourier urnonlin urthr urquant urrals urvol urboot urseas urlong uri2 urlasso urpers"),
        ("Nonlinearity, chaos and bubbles", "nltest chaos urbub bubtest bubdate bubmon"),
        ("Predictors", "leadlag vsel gets imp wcoh"),
        ("Test design", "design")]),
    ("prob", "2. Problems and solutions", "healing", "Find the problem, measure it, then compare two ways in the test period: treat the series, or keep it as it is and use a model that contains the problem.", [
        ("All problems", "pball"),
        ("One by one", "pbseason pbtrend pbout pbbreak pbvar pbgap pbzero pbshort pbcoll"),
        ("Tools", "trans missing outliers bp sat tvpath")]),
    ("lin", "3. Traditional linear models", "show_chart", "The benchmarks and the classical linear models of econometrics.", [
        ("Benchmarks", "mean naive snaive drift window"),
        ("Regression and smoothing", "tslm ses holt hw stlf"),
        ("ARIMA family", "ar arma arima sarima autoarima subset"),
        ("With predictors", "arimax dhr dlag adl tfn"),
        ("Several series", "var ecm")]),
    ("nl", "4. Traditional nonlinear models", "timeline", "Growth curves, thresholds, smooth transitions, changing variance and counts.", [
        ("Growth and diffusion", "growth bass grey"),
        ("Nonlinear dynamics", "setar star expar bilinear kernel"),
        ("Changing variance", "garch ewma"),
        ("Demand with zeros", "croston")]),
    ("comp", "5. Competition winners", "emoji_events", "The methods that did best in the M competitions.", [
        ("Theta and its relatives", "theta otm dstm dotm theta4"),
        ("M3 and M4", "comb card cardt delta rho scum m4wma groec fforma esrnn")]),
    ("advl", "6. Advanced linear models", "stacked_line_chart", "State space, long memory, Bayesian and large systems, changing coefficients.", [
        ("State space", "ets ces tbats ucm bsts prophet"),
        ("Memory and changing coefficients", "arfima tvpar dma"),
        ("Systems", "bvar vecm favar")]),
    ("advn", "7. Advanced nonlinear models", "ssid_chart", "Regimes, score-driven models, functional coefficients, advanced volatility and changing systems.", [
        ("Regimes and shapes", "msar fcar aar qar"),
        ("Score-driven, counts, diffusions", "gas ingarch sde"),
        ("Volatility", "har svol msgarch risk"),
        ("Systems", "tvpvar tvar"),
        ("Bubbles", "lppls")]),
    ("ml", "8. Machine learning", "account_tree", "Learners on lagged values. Every option is ready; one button runs the forecast.", [
        ("Shrinkage and components", "ridge lasso bayesreg robreg l2boost csr plsr"),
        ("Neighbours and kernels", "knn svr gpr"),
        ("Trees and forests", "tree mtree bagging rf extra bart"),
        ("Boosting", "ada gbm hgb xgb lgbm cat ngb"),
        ("Curves, rules and formulas", "mars gamml ppr rulefit gplearn"),
        ("Fast networks", "nnar elm rbfnet esn gmdh"),
        ("Automatic", "autoai")]),
    ("dl", "9. Deep learning", "hub", "Neural networks for sequences, with all their variants.", [
        ("Feed-forward", "dlmlp dlnbeats dlnhits dltide dltsmixer dlkan"),
        ("Recurrent", "dlrnn dllstm dlgru dlxlstm dlseq dldeepar"),
        ("Convolutional", "dlcnn dltcn dlwavenet dlscinet dltimesnet"),
        ("Attention and transformers", "dltrans dlinformer dlautoformer dlpatch dlitrans dltft"),
        ("Linear and frequency", "dllinear dlfreq"),
        ("State space and continuous time", "dlmamba dlode"),
        ("Generative and Bayesian", "dlgen dlbayes")]),
    ("fuz", "10. Fuzzy time series and neuro-fuzzy", "blur_on", "Fuzzy sets, relations and rules: the ordinary methods, richer sets, rules that learn, fuzzy regression, and hybrids with econometrics and artificial intelligence.", [
        ("Before the model", "ftlab"),
        ("First generation", "ftsong ftchen fthwang ftchsu ftsingh"),
        ("Weights and direction", "ftyu ftcheng ftefendi ftsadaei fthuarng"),
        ("Probabilities and chains", "ftpw fttsaur"),
        ("High order, season, predictors", "fthigh ftseas ftmulti"),
        ("Rules that change", "fttv ftnonst"),
        ("Intervals and ensembles", "ftclus ftopt ftens"),
        ("Richer fuzzy sets", "ftint fthes ftpic ftneu fttype2"),
        ("Fuzzy regression", "fzreg fzarima"),
        ("Neuro-fuzzy and rule learning", "fzwm fzts fzanfis fzit2 fznfn fzlol fzevol fzfrf fzfcm"),
        ("Fuzzy hybrids", "ftann hyfuz hyfuzd")]),
    ("fm", "11. Foundation models", "public", "Models that were trained on many series before they see yours.", [("Ready-made models", "fmchronos fmtimesfm fmothers fmguide")]),
    ("hyb", "12. Hybrid models", "merge", "Econometrics and artificial intelligence joined in one forecast.", [
        ("Build your own", "hybrid"),
        ("Econometric model and learner", "hyarima hyets hyprophet hyucm hyecm"),
        ("Volatility and networks", "hygarch hyhar"),
        ("Systems and networks", "hyvar hyvecm hyfactor"),
        ("Decompose, forecast, add", "hydecomp hywave hyemd")]),
    ("comb", "13. Combination of forecasts", "join_full", "Weights, pools and stacking.", [("Combination", "combo density stacking")]),
    ("types", "14. Types of forecast", "category", "Rolling, direct, hierarchical, quantile, event, conditional and more.", [
        ("How the forecast is made", "strategies rolling"),
        ("What is forecast", "intervals quantf events direction extremes gar"),
        ("Aggregation", "hier temporal"),
        ("Conditional", "scenario conditional judgment"),
        ("Backwards", "backcast")]),
    ("now", "15. Nowcasting", "update", "The present, before the statistics are published.", [("Before the model", "nowcal"), ("All methods, one button", "nowrace"), ("Regressions and learners", "bridge midasf nowml"), ("Systems", "dfm news mfvar"), ("Frequencies", "disagg"), ("Late and revised data", "revise triangle")]),
    ("eval", "16. Evaluation", "grading", "Criteria, tests and diagnostics for any forecasts, including your own.", [("Point forecasts", "evown evtest evstab evrat evhor"), ("Distributions and events", "evdens evevent"), ("Decisions", "evvalue")]),
    ("fore", "17. Foresight", "explore", "The long term, where several futures are possible.", [
        ("Scenarios", "fsaxes fsmodel fsstress fsmorph fscross"),
        ("System and actors", "fsmicmac fsksim fsmactor"),
        ("Experts", "fsdelphi fselicit fsref"),
        ("Signals and consequences", "fsscan fsearly fswheel fstrend"),
        ("Long-run projections", "fscone fsgrowth fspop fssub fslearn"),
        ("Decisions", "fsback fsrobust")]),
]
FAMILIES = [(k, n, i, d, [(g, [PAGES[q] for q in ks.split() if q in PAGES]) for g, ks in G if any(q in PAGES for q in ks.split())]) for k, n, i, d, G in PLAN]
FAMILIES = [f for f in FAMILIES if f[4]]
GROUPS = [(g, m) for *_, G in FAMILIES for g, m in G]
FAMILY = {q[0]: f[0] for f in FAMILIES for _, m in f[4] for q in m}
ALLPAGES = PAGES
LEFT = [k for k in PAGES if k not in FAMILY]
