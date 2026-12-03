# Task families beyond binary classification

> Historical assessment/example. CFT 0.3.0 task defaults and implemented behavior are documented in [task-flows.md](task-flows.md) and [product_status.md](product_status.md). Statements about planned features or default matrices below describe the original assessment date.

Candidate public demos are assessed in
[the multiclass/regression dataset shortlist](public-multiclass-regression-datasets.md).

The standard clinical report design should be shared, with task-specific evidence,
metrics, plots and method compatibility. These are requirements, not implemented
regression or multiclass features. Current native reporting covers binary
classification and an experimental CLI-only CoxPH survival baseline.

| Task | Minimal labelled prediction file | Performance and subgroup comparisons |
|---|---|---|
| Binary classification | Outcome, event probability, sensitive attributes | Discrimination, calibration, threshold-dependent sensitivity/specificity/PPV and selection gaps |
| Multiclass classification | Outcome class, one probability column per declared class, sensitive attributes | Confusion matrix, log loss, per-class discrimination/calibration and TPR/FPR/PPV/selection gaps; explicitly macro and weighted summaries |
| Continuous regression | Observed numeric outcome, numeric prediction, sensitive attributes | MAE, RMSE, signed residual bias, observed-vs-predicted calibration, group errors and error gaps in outcome units; interval coverage/width when provided |
| Right-censored survival | Observed duration, event indicator, sensitive attributes, plus declared-time event probabilities or survival curves | Censoring-aware concordance, horizon AUC/Brier/calibration and fixed-horizon decision gaps; score-only input supports a restricted ranking audit |

Outcome-free inputs can describe predictions and their distribution across groups,
but cannot estimate outcome-dependent accuracy or error parity. Censored event
times must not be treated as complete numeric regression labels. CoxPH is itself
a survival regression model; logistic regression is a classification model.

## Continuous regression

Define outcome units, meaningful error magnitudes, prediction origin and whether
over- or under-prediction causes more harm. Report group MAE/RMSE and signed
residuals, not just a global R-squared. Similar average errors can conceal opposite
signed biases. Prediction-distribution parity is a separate criterion, not a
guarantee of equal prediction quality. Bounded group loss is a researched fairness
constraint; it is not interchangeable with binary equal opportunity.

The GUI should select a continuous numeric outcome/prediction, omit a positive
class and probability cutoff, show units on plots, and enable only verified
regression methods. A clinically justified decision rule may add a separate
decision audit; it must not silently replace the regression audit.

## Multiclass classification

Require a declared class list and unambiguous probability-column mapping. Validate
nonnegative finite probabilities and row sums near one; reject missing classes or
ambiguous score columns. A class prediction alone supports hard-decision metrics,
not probability calibration/log loss. Display class-by-sensitive-group counts and
warnings when a class has few or zero observed outcomes.

Report each clinically important class separately. Macro averaging gives classes
equal weight; weighted averaging gives common classes more weight and may conceal
rare-class harm. A single aggregate fairness gap can conceal class-specific harms.
Independent one-vs-rest thresholds can produce multiple/no selected classes, so
binary postprocessors need a verified joint decision rule before reuse.

The GUI needs a class/probability mapping and a class selector for subgroup plots.
Ordered categories, multilabel outcomes and competing-risk survival are separate
contracts; none should be inferred merely from a numeric target's number of values.

## Shared config and report

One modular config should declare task, input roles, units/classes/horizons,
prediction origin, model/metrics, sensitive attributes, and optional study context
and attestations. Task selection controls required fields and eligible methods;
it must not reset the context or model specification. Existing binary configs
continue through a legacy adapter. Full schema/GUI implementation remains in the
v0.2.0 backlog, separate from the CoxPH example path.

Sources: [scikit-learn metric definitions and multiclass averaging](https://scikit-learn.org/stable/modules/model_evaluation.html),
[Fairlearn classification and regression fairness](https://fairlearn.org/v0.12/user_guide/fairness_in_machine_learning.html),
[Agarwal et al., Fair Regression (ICML 2019)](https://proceedings.mlr.press/v97/agarwal19d.html).
