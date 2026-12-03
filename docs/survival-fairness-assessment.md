# Survival modelling and fairness: implementation assessment

> Implementation update, 1 November 2026: see [task-flows.md](task-flows.md) for the four native task flows and capability gate. Source-specific provenance and literature assessments below retain their original dates; nonbinary fairness interventions remain disabled.

Reviewed 30 October 2026. Recommendations below are design proposals, not
implemented toolkit capabilities or validated clinical interventions. The
assessment covers baseline covariates, one event type and right censoring.
Longitudinal repeated measurements, time-varying covariates, recurrent events,
competing risks and left/interval censoring need separate contracts and tests.
Adding a Cox model does not by itself implement longitudinal modelling.

Follow-up work on 30 October: the full public sources have been downloaded and
validated in [public-survival-datasets.md](public-survival-datasets.md).
Method-level postprocessing review is in
[survival-intervention-literature.md](survival-intervention-literature.md);
task-dependent report/UI requirements are in
[classification-survival-reporting-gui.md](classification-survival-reporting-gui.md).
Model/backend integration remains planned.

## Recommended first milestone

Build a useful survival audit with no intervention: optional penalized CoxPH,
supplied-prediction support, cohort/group follow-up summaries, censoring-aware
performance and subgroup disparities. Preserve the standard HTML/PDF design,
but label time horizons and estimands rather than reusing binary metric names
without qualification. Gate survival mitigation separately.

| Backend | Proposed role | Important distinction |
|---|---|---|
| lifelines CoxPH | First optional individual prediction model | Needs duration/event columns, preprocessing, convergence reporting, proportional-hazards checks and absolute-risk predictions |
| Kaplan-Meier | Cohort/group survival estimates and reference curves | A nonparametric descriptive estimator, not a replacement for an individual multivariable predictor |
| scikit-survival Coxnet/RSF | Later regularized/nonlinear model options and established metrics | Additional compiled/numerical dependencies need a compatible release matrix |
| XGBoost AFT | Later nonlinear time-to-event option | Needs bounded labels and a distribution-aware adapter; a point time prediction is not a probability |

lifelines exposes CoxPH fitting with right censoring and survival-function
prediction; this supports an adapter returning risk at requested horizons.
[CoxPHFitter documentation](https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html).
Kaplan-Meier is already available through lifelines, including confidence
intervals and group curves, so scikit-survival is not necessary merely to draw
KM curves. [KaplanMeierFitter documentation](https://lifelines.readthedocs.io/en/latest/fitters/univariate/KaplanMeierFitter.html).

XGBoost AFT accepts an exact event as [time,time] and right censoring as
[time,infinity]. The documented training route uses DMatrix lower/upper bounds
and `xgboost.train`, not a naive XGBRegressor label. To return S(t), retain the
selected AFT distribution, scale and model margin and validate the resulting
CDF against a reference implementation.
[Official AFT tutorial](https://xgboost.readthedocs.io/en/stable/tutorials/aft_survival_analysis.html).

## Dependencies are an explicit release decision

The repo currently pins NumPy <2 and scikit-learn >=1.3,<1.5. The local cft
environment has Python 3.11.15, NumPy 1.26.4 and scikit-learn 1.4.2; lifelines,
scikit-survival and XGBoost are not installed there. Survival experiment scripts
also reference a private local metrics installation, which is not a portable
package dependency.

The currently documented scikit-survival release requires Python >=3.11,
NumPy >=2 and scikit-learn 1.9, conflicting with this project's numerical
constraints. Do not add an unbounded extra and assume it installs.
[Current dependency documentation](https://scikit-survival.readthedocs.io/en/stable/install.html).
Older releases have different requirements; for example 0.22.2 documents
scikit-learn 1.3. That is evidence for evaluating a historical compatible
matrix, not a tested pin for the present environment.
[Versioned dependency documentation](https://scikit-survival.readthedocs.io/en/v0.22.2/install.html).

Evaluate two routes in clean environments: retain the classification stack
with explicitly tested survival pins, or upgrade the common stack and rerun
all classification/Fairlearn/AIF360 compatibility tests. A third option is an
isolated optional backend. Keep model, evaluation and PDF extras separable.
Grey out missing backends in the web UI; the CLI must report an unavailable
dependency, never silently substitute LR or claim the requested method ran.

## Survival data and predictions

Training data need baseline covariates, observed duration, event indicator and
sensitive attributes. Event=1 means the event occurred at that duration;
event=0 means right censoring there, not permanent absence of the event.
Record time origin, duration units, endpoint definition and censoring basis.

A proposed prediction-only file, with horizons explicitly mapped in config:

```csv
row_id,split,Sex,AgeBand,duration,event,survival_365d,survival_1095d
example_1,test,Female,50+,800,1,0.95,0.70
example_2,test,Male,18-49,600,0,0.98,0.89
```

These are invented format examples, not patient data. Config must distinguish
S(t) from event risk 1-S(t), partial hazard, ranking score and predicted time.
Survival probabilities must be in [0,1] and nonincreasing across increasing
horizons. A risk score alone supports ranking metrics, not absolute-risk
calibration/Brier scoring. A Cox hazard score without baseline survival cannot
be interpreted as a five-year event probability. Separate validation/calibration
and test predictions are needed to fit and then evaluate a post-hoc policy.

Do not infer a validated negative outcome from a missing endpoint field or a
last-contact date alone: endpoint-free ascertainment through that date is a
data-definition requirement. Survival modelling cannot repair an unconfirmed
follow-up definition. Reject unsupported competing-event coding rather than
silently treating another event as ordinary noninformative censoring.

## Censoring-aware evaluation

Use established implementations of IPCW concordance, cumulative/dynamic AUC
and time-dependent Brier/IBS, alongside a clearly named Harrell C-index.
Harrell's statistic can be optimistic with heavy censoring. Restrict evaluation
to supported horizons and report censoring-reference provenance. Brier/IBS
require survival probabilities, while concordance can use ranking scores.
[scikit-survival evaluation guide](https://scikit-survival.readthedocs.io/en/stable/user_guide/evaluating-survival-models.html).

For a fixed horizon tau, let U=min(T,C), delta indicate an observed event, and
G describe censoring survival. A standard IPCW construction assigns event
contributions delta*I(U<=tau)/G(U-) and event-free contributions
I(U>tau)/G(tau). Early-censored observations do not become negative labels.
Weighted case/control contributions can define horizon-specific sensitivity,
specificity, PPV and decision utility. This is the proposed basis for new
estimators, not a claim that current classification methods support it.
[Time-dependent metrics API](https://scikit-survival.readthedocs.io/en/stable/api/metrics.html).

Prespecify the censoring estimator, fitting/reference data, tie convention,
support limits, weight truncation and uncertainty method. Independent censoring
or an appropriate conditional version is an assumption, not guaranteed by
using weights. Group/site-specific censoring can require a conditional model;
an unstable small-group KM estimate is not automatically an improvement.
Reject unsupported horizons or near-zero G; show weight diagnostics, effective
sample sizes, events, at-risk counts and censoring by subgroup. Distinguish
metric estimation from fitting or selecting an intervention on test outcomes.

For uncertainty, use patient-level bootstrap respecting clusters/repeated
observations and the nuisance-estimation protocol. Small descriptive gaps can
be shown with warnings, but a warning does not make a zero-event denominator
defined or an unsupported IPCW estimate identifiable. Censoring assumptions
and sensitivity analyses remain essential even for a report-only audit.

## Which existing interventions transfer?

This table is engineering judgement for the proposed toolkit, not a claim
that all adapters have published guarantees.

| Family | Proposed treatment |
|---|---|
| Fixed/global thresholds | Apply to declared risk 1-S(tau); evaluate with horizon-specific censoring-aware metrics |
| Demographic parity | Selection-rate parity can be fitted from validation scores/groups without event labels; it targets decisions at tau, not survival-curve or clinical equity |
| Equal opportunity / equalized odds / clinical floors | Rebuild fitting objectives using censoring-aware rates; changing only reported metrics is insufficient |
| Fairlearn / AIF360 classification wrappers | Disabled for native survival unless a separately validated adapter fits the correct target; passing event_observed as y is incorrect |
| Deferral | A score/uncertainty rule can be applied at a horizon, but risk estimation, retained-population evaluation and group coverage must account for censoring; clinical review outcomes remain unknown |
| Counterfactual score methods | Need model access or counterfactual survival predictions, consistent preprocessing and horizon semantics; no automatic causal or survival-fairness guarantee |
| Reweighting | Do not equate group reweighting with IPCW. Combining sampling/fairness/censoring weights changes the estimand and needs separate validation |
| Calibration / multicalibration | Prefer survival-specific methods or validated pseudo-outcome/IPCW methods; ordinary binary isotonic/Platt fitting on event flags is unsuitable |

At one horizon, score-only postprocessing is an achievable first experiment.
Across horizons, independent repairs can create crossing or increasing survival
curves. Enforce curve coherence and recheck fairness after repair. Rank-based,
calibration-based and decision-based fairness are different objectives and may
conflict. The report should expose trade-offs rather than name one universal
best method.

## Relevant research, with intervention type distinguished

| Work | What it contributes | Relevance and limit |
|---|---|---|
| [Zhao & Ng, ECML PKDD 2023](https://link.springer.com/chapter/10.1007/978-3-031-43427-3_28) | Survival-specific pre/postprocessing, evaluated with CoxPH and RSF | Direct precedent for model-agnostic survival fairness; review assumptions and reproduce before adopting |
| [Ye & Li, revised preprint 2025](https://arxiv.org/abs/2405.15948) | Black-box postprocessing for survival-probability/RMST multicalibration using pseudo-observations | Particularly relevant to subgroup calibration and domain shift; not an off-the-shelf EO threshold optimizer |
| [Qi et al., ICML 2024](https://proceedings.mlr.press/v235/qi24a.html) | Conformalized Survival Distributions, a generic calibration postprocess | Survival-calibration precedent; marginal calibration is not a guarantee of protected-group EO |
| [Qi et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9c8df8de46c1a1b39b30b9f74be69c02-Abstract-Conference.html) | Conditional-distribution calibration using censored observations | Useful research direction for subgroup calibration; verify assumptions and scope of guarantees |
| [Do et al., MLHC 2023](https://proceedings.mlr.press/v219/do23a.html) | FAST: mutual-information regularization for demographic parity in predicted survival time | In-processing, not a drop-in post-hoc intervention |
| [Hu & Chen, JMLR 2024](https://jmlr.org/papers/v25/23-0888.html) | Survival DRO with sample splitting and an exact Cox formulation | In-processing robust loss; not equivalent to this toolkit's inference-time CF/DRO methods |
| [Xie & Ge, preprint 2025](https://arxiv.org/abs/2502.02567) | Horizon-specific EO, conditional-mutual-information regularization and censored-data augmentation | Shows explicitly time-indexed fairness targets; not an existing Fairlearn/AIF360 survival adapter |

For Ye & Li, censoring assumptions matter: the current manuscript considers
independent censoring and a conditional alternative with censoring-weighted
pseudo-observations. Avoid presenting pseudo-observations as eliminating
informative-censoring problems without assumptions.
[Manuscript assumptions](https://arxiv.org/html/2405.15948v4).

## Public datasets with audit attributes

| Dataset | Survival and sensitive information | Proposed use and exclusions |
|---|---|---|
| [SUPPORT2, UCI](https://archive.ics.uci.edu/dataset/880/support2) | 9,105 patients; death and follow-up duration; sex, age, race and socioeconomic fields | Primary clinical example. Existing loader uses hospdead and drops d.time: add a separate survival loader, not a label switch. Validate death/d.time; exclude post-outcome variables, costs, DNR and target-derived prognostic fields according to prediction time. Handle missing race explicitly. |
| [FLCHAIN, scikit-survival](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.datasets.load_flchain.html) | 7,874 subjects; death/futime; sex and age | Second reproducible example with censoring. Exclude chapter, which records cause of death for decedents and would leak outcome information. Verify redistributability before bundling raw data. |

Public availability does not make historical group labels representative of
all present-day populations. Verify source version, access/licence terms,
prediction origin, group support and missingness. Keep real-data integration
examples separate from synthetic unit tests with known event/censoring
mechanisms. Include unequal censoring, zero-event groups and unsupported time
horizons in the test matrix before making a survival-fairness claim.

Release recommendation: shared classification reporting/configuration first;
then CoxPH plus a usable censoring-aware survival audit; then gated survival
postprocessing research. Backend variety should follow correctness of the
outcome, prediction and evaluation contracts.
