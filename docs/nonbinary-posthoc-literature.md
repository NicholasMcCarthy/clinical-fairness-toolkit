# Post hoc fairness methods beyond binary classification

**Implementation update, 2 November 2026:** CFT 0.4.0 now provides optional native
implementations and a separate EquiSurv curve API. Current contracts, pinned
reference code and implementation limits are in
[native post-processing](native-postprocessing.md). The dated research
assessment below preserves the pre-implementation context of 1 November.

Assessment dated 1 November 2026. CFT's multiclass, regression and survival
flows currently enable baseline only. The methods below are research candidates,
not implemented toolkit capabilities or clinically validated interventions.

There are substantive post-hoc methods for all three tasks. Their targets differ:
classification decision parity, regression output-distribution parity, prediction
interval coverage, subgroup calibration and survival-curve adjustment are not
interchangeable. Keeping a base model frozen does not mean that its postprocessor
needs no fitting data, labels, auxiliary models or sensitive attributes.

This is a focused reading list rather than a systematic review. Method and
assumption passages were inspected for the main candidates. CiPOT, KSP, private
regression and the 2026 ensemble extension remain abstract-level screening
candidates; they need fuller algorithm and implementation review before selection.

## Surveys and reading guides

- **Caton and Haas, Fairness in Machine Learning: A Survey.** A useful broad
  taxonomy of pre-, in- and post-processing, including regression beyond its
  predominantly classification literature. Use it to organize fairness notions
  and intervention stages, not as a survival implementation specification.
  [ACM article](https://doi.org/10.1145/3616865),
  [authors' preprint](https://arxiv.org/abs/2010.04053).
- **Zhao, Fair and optimal prediction via post-processing, AI Magazine, 2024.**
  A focused overview of optimal transport and linear-program approaches across
  classification and regression, including the assumptions behind optimality.
  This is an author-led research overview, not an exhaustive survey.
  [Article](https://onlinelibrary.wiley.com/doi/full/10.1002/aaai.12191).
- **Mackin et al., Post-processing methods for mitigating algorithmic bias in
  healthcare classification models, BMC Digital Health, 2025.** An extended
  umbrella review: 11 reviews and 16 eligible primary studies, focused on binary
  healthcare classification. It supports a clinical evidence review but cannot
  establish that the same methods transfer to multiclass, regression or survival.
  [Review](https://link.springer.com/article/10.1186/s44247-025-00166-4).

## Multiclass classification

**Putzel and Lee, Blackbox Post-Processing for Multiclass Fairness, 2022.** A
direct extension of binary post-processing using a linear program over
group-specific probabilities of replacing one predicted class with another.
It includes equality constraints on group-conditional confusion matrices.
The adjustment can operate on hard predicted labels, with true labels and groups
needed for fitting. This is a good transparent first comparator; randomized
decisions and sparse class-by-group cells need explicit handling.
[Paper](https://arxiv.org/abs/2201.04461),
[authors' implementation](https://github.com/scotthlee/fairness/tree/aaai).

**Alghamdi et al., Beyond Adult and COMPAS: Fair Multi-Class Prediction via
Information Projection, NeurIPS 2022 — FairProjection.** Projects a pretrained
probabilistic classifier onto a set satisfying group-fairness constraints.
It addresses multiclass outputs and overlapping groups. This is a strong
probability-output comparator. Its constraint construction and auxiliary
probability estimates must be reproduced; it is not an adapter for a single
positive-class score. The probabilistic decision semantics must also be retained:
an arbitrary argmax decoder does not inherit every constraint on randomized
predictions.
[Paper](https://proceedings.neurips.cc/paper_files/paper/2022/file/fd5013ea0c3f96931dec77174eaf9d80-Paper-Conference.pdf).

**Xian, Yin and Zhao, Fair and Optimal Classification via Post-Processing,
ICML 2023.** Optimal transport connects multiclass/multigroup demographic parity
to an accuracy trade-off. It derives a postprocessor for score functions;
Bayes-optimal accuracy claims require Bayes-optimal scores. Useful as a focused
DP comparator, rather than an equal-opportunity method. Group-specific mappings
require the group at inference, and finite calibration samples do not establish
parity in a different population.
[Paper](https://proceedings.mlr.press/v202/xian23b.html).

**Xian and Zhao, A Unified Post-Processing Framework for Group Fairness in
Classification, 2024 preprint, revised December 2024 — LinearPost.** A linear
program supports statistical parity, equal opportunity and equalized odds for
multiclass tasks. Attribute-aware and attribute-blind variants have different
inputs: the latter needs predicted group memberships or joint group/outcome
probabilities. Its fairness guarantees depend on the stated calibration
conditions, and optimality on base predictors. This is a useful broader second
prototype after a simple confusion-matrix LP.
[Paper](https://arxiv.org/abs/2405.04025),
[authors' code and input contract](https://github.com/uiuctml/fair-classification).

### Multiclass requirements for CFT

Preserve all class labels and either the complete probability vector or the hard
decision required by the selected algorithm. A single model_prob column is
insufficient for a general multiclass score postprocessor. Fit adjustments on
development data, fix class order and randomization policy, and evaluate on an
untouched test cohort. Record per-class support, confusion matrices, class-wise
gaps, macro/weighted utility and the actual decision rule. Distinguish class-wise
TPR equality from equality of the entire conditional confusion matrix.

Do not independently fit one binary threshold optimizer per class: multiple or
no classes can be selected, and a subsequent tie-break changes the policy whose
fairness was fitted. Joint multiclass semantics are a prerequisite. A default
clinical misclassification cost matrix also requires justification; classes are
not necessarily equally harmful to confuse.

## Continuous regression

**Chzhen, Denis, Hebiri, Oneto and Pontil, Fair Regression with Wasserstein
Barycenters, NeurIPS 2020.** Transforms each group's score distribution towards
a common Wasserstein barycenter using quantile maps. The target is demographic
parity of the complete prediction distribution. Once a regressor exists,
estimating the maps can use scores and groups without outcome labels; outcomes
are still needed to assess error and choose a useful trade-off. This is my first
point-prediction prototype recommendation. Group membership is needed at inference.
[Paper](https://proceedings.neurips.cc/paper_files/paper/2020/hash/51cdbd2611e844ece5d80878eb770436-Abstract.html).

**Chzhen and Schreuder, A minimax framework for quantifying risk-fairness
trade-off in regression, Annals of Statistics, 2022.** Extends the transport
framework to partial fairness, with a black-box post-processing strategy.
In its convention alpha=0 is full DP and alpha=1 is unconstrained regression.
Useful for an explicit trade-off curve rather than one full-parity point.
State the fairness measure used; it is not simply equality of mean predictions
or equality of MAE.
[Paper](https://arxiv.org/abs/2007.14265),
[journal DOI](https://doi.org/10.1214/22-AOS2198).

**Romano, Barber, Sabatti and Candès, With Malice Toward None: Assessing
Uncertainty via Equalized Coverage, Harvard Data Science Review, 2020.** A
conformal wrapper gives group-conditional prediction interval coverage under
exchangeability; the paper includes MEPS. This is particularly relevant to the
clinical regression suite. It changes interval uncertainty, not necessarily
point predictions or MAE. Report interval width alongside achieved coverage:
equal nominal coverage does not imply equal precision, and finite-sample
coverage guarantees are not exact equality of every observed group percentage.
[Paper](https://hdsr.mitpress.mit.edu/pub/qedrwcz3/download/pdf).

**Xian, Li, Kamath and Zhao, Differentially Private Post-Processing for Fair
Regression, ICML 2024.** Privately estimates output distributions with histograms,
then uses transport to their barycenter to seek statistical parity. Relevant
when protecting the data used to fit the postprocessor is an explicit
requirement; it adds privacy and discretization trade-offs. It does not make
an already trained, non-private base model private. Avoid confusing differential
privacy with the separate abbreviation DP for demographic parity.
[Paper](https://proceedings.mlr.press/v235/xian24b.html).

### Regression requirements for CFT

Begin with non-private quantile transport and a documented partial-parity
variant. Compare MAE, RMSE, signed residuals and worst-group errors alongside a
distributional fairness measure. Equal output distributions do not imply equal
prediction errors, calibration or clinical benefit. In particular, predicted
healthcare expenditure and medical need are different targets; equalizing the
former is not evidence of equitable care.

Reference-group weights, ties, discrete/zero-heavy outcomes, unseen groups,
out-of-range scores and any transformation of the outcome must be specified.
Quantile maps should be learned on development scores, not the final test cohort.
Group-conditional conformal intervals are a separate work package needing
held-out calibration residuals and interval-output evidence.

## Right censored survival

**Zhao and Ng, Fairness-Aware Processing Techniques in Survival Analysis:
Promoting Equitable Predictions, ECML PKDD 2023 — EquiSurv.** Section 3.2
averages a fitted survival function over sensitive values in a reference
population. It is a direct model-access analogue of empirical counterfactual
averaging. Censoring is handled in fitting the survival model, not by labelling
censored patients negative. The result removes dependence on the supplied
sensitive value at fixed other covariates; this is not proof of marginal DP,
equalized odds or causal fairness. Prediction-only input would need the
counterfactual curves, not one observed score.
[Paper](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2023/ads_demo/lncs14174449.pdf),
[authors' repository](https://github.com/noorazhaoz/EquiSurv).

**Ye and Li, Multicalibration for Modeling Censored Survival Data with
Universal Adaptability, 2024 preprint, v4 July 2025.** A black-box boosting
postprocessor uses jackknife pseudo-observations for survival probability or
restricted mean survival time. This is the strongest direct subgroup-calibration
candidate in this shortlist. The method uses calibration/validation data and
an auditing function class; it is not an ordinary binary MCBoost call on event
flags. Censoring and covariate-shift assumptions are explicit. Its subgroup
calibration target is distinct from equal opportunity.
[Paper and algorithms](https://arxiv.org/html/2405.15948v4).

**Qi, Yu and Greiner, Conformalized Survival Distributions: A Generic
Post-Process to Increase Calibration, ICML 2024 — CSD.** A curve/quantile
calibration comparator, not a protected-group parity method. Its censoring
section examines surrogate construction, including KM-based approaches.
The discrimination result concerns concordance using predicted mean/median
survival time; it is not a guarantee for every horizon's AUROC. Appendix D.2
also notes that repairing non-monotonic curves can invalidate the ordering
guarantee. Assess censoring assumptions, curve repair and subgroup reliability
separately before presenting this as a fairness intervention.
[Paper](https://proceedings.mlr.press/v235/qi24a.html),
[full text](https://arxiv.org/pdf/2405.07374).

**Qi, Yu and Greiner, Toward Conditional Distribution Calibration in Survival
Prediction, NeurIPS 2024 — CiPOT.** Extends the distribution-calibration line
towards conditional calibration, with asymptotic guarantees under its setup.
It is relevant to heterogeneous patients but should not be labelled a finite
sample guarantee for every protected intersection or an EO optimizer.
[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9c8df8de46c1a1b39b30b9f74be69c02-Abstract-Conference.html).

**Park et al., KSP: Kolmogorov-Smirnov metric-based Post-Hoc Calibration for
Survival Analysis, NeurIPS 2025.** A newer calibration comparator that avoids
discretization or a KM estimator in its stated formulation. This does not
remove the need to assess censoring assumptions and protected-group performance.
Keep it on the calibration shortlist rather than promise group parity from its
overall calibration result.
[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2328055904782718472d4583a199eb79-Abstract-Conference.html).

**Zhao and Ng, A Model Ensemble-Based Post-Processing Framework for
Fairness-Aware Prediction, 2026 preprint, v2 14 October 2026.** Its abstract
reports classification, regression and survival experiments. This is an emerging
cross-task candidate, not a specification for reusing one binary wrapper. The
ensemble inputs, optimization, censoring treatment, licence and reproduction
need review before a backend decision.
[Preprint](https://arxiv.org/abs/2603.18838).

### What censoring changes

At horizon tau the target is whether an event occurs by tau. A person censored
before tau has unknown status. Dropping all such people, treating them as
negatives, or treating their last observation as their event time changes the
target or introduces bias.

For inverse probability of censoring weighting (IPCW), let G be the probability
of remaining uncensored. Observed cases contribute inverse G at their event
time, and known event-free controls contribute inverse G at the horizon, using
a consistent convention for time ties. Under suitable conditional independence
and positivity, the weights reconstruct the target event/nonevent population.
When censoring depends on group or clinical covariates, a pooled censoring curve
may be inadequate; an appropriate conditional estimator or justified strata
are needed. See the paper's assumptions in
[Ye and Li](https://arxiv.org/html/2405.15948v4) and the estimators in
[scikit-survival's evaluation guide](https://scikit-survival.readthedocs.io/en/v0.23.1/user_guide/evaluating-survival-models.html).

This has different consequences for different interventions:

- **Fixed-horizon DP decisions:** selection rates use scores and groups for
  the complete eligible cohort; event labels are not needed to fit that
  constraint. Clinical utility and error-rate evaluation still need censoring
  handling. This targets an action policy at one horizon, not fairness of a
  complete survival distribution.
- **Equal opportunity, equalized odds, predictive-value or sensitivity floors:**
  fitting as well as evaluation must use compatible IPCW or pseudo-outcome
  estimators. Applying IPCW only to the final report does not fix a policy fitted
  on incorrect binary labels. Verify support and effective sample sizes.
- **Deferral:** a prespecified risk/uncertainty rule can select cases for review,
  but an error-based rule needs a survival-specific target. Report group coverage,
  retained and deferred cohort characteristics, and outcomes where estimable.
  Excluding difficult patients is not proof that their care improved.
- **Curve recalibration or averaging:** preserve probabilities in [0,1] and
  non-increasing survival curves. Independently repairing different horizons can
  break time consistency or invalidate a calibration/ranking guarantee. Fixed
  nonnegative mixture weights summing to one preserve valid survival curves;
  empirical fairness still needs evaluation.

IPCW cannot identify arbitrary informative censoring from observed data alone.
State assumptions, show censoring support by group and use sensitivity analyses.
The present CFT baseline explicitly warns about its pooled train-reference
censoring estimate; adding an intervention does not resolve that limitation.
Current native baselines also exclude sensitive audit attributes from predictors,
so the EquiSurv sensitive-input averaging prototype would need an explicit
separate model-access contract to have a direct effect.

## Relevant work that is not frozen model postprocessing

[Agarwal, Dudik and Wu, Fair Regression, ICML 2019](https://proceedings.mlr.press/v97/agarwal19d.html)
provides statistical-parity and bounded-group-loss formulations with reduction-based
learning. It is useful for regression objectives but is not a drop-in frozen
regressor postprocessor.

[Hu and Chen, Fairness in Survival Analysis with Distributionally Robust
Optimization, JMLR 2024](https://jmlr.org/papers/v25/23-0888.html) changes survival
training losses, including Cox variants, to address worst-case subpopulations.
It is survival-specific fairness evidence, but it requires learning a different
model. It must not be presented as inference-only DRO averaging in CFT.

## Proposed implementation order

| Priority | Candidate work package | Minimum release gate |
|---|---|---|
| First | Dataset-only descriptive audit | Correct full-cohort denominators, subgroup/intersection support, outcome semantics and survival follow-up; no predictive training. See the [proposal](dataset-only-audit-proposal.md). |
| Next | Multiclass confusion-matrix LP; compare LinearPost or FairProjection | Joint class decision, support checks, seeded randomization where needed, held-out utility and achieved constraints, documented input requirements. |
| Next | Regression quantile transport with partial parity | Distributional fairness plus error/residual trade-offs; weights/ties/unseen-group policy; independent development/test evidence. |
| Separate | Group-conditional regression prediction intervals | Dedicated calibration data, coverage and interval-width evidence; exchangeability and clustering assumptions. |
| Survival policy stage | Fixed-horizon DP/deferral, then IPCW EO/floors | Censoring-aware fitting where labels are required, conditional-censoring assessment, group coverage/uncertainty and no-censoring reduction checks. |
| Survival calibration stage | Ye/Li subgroup multicalibration; CSD as a calibration comparator | Reproduce pseudo-outcome/censoring estimator, calibration split or justified cross-fitting, curve/quantile coherence and subgroup reliability. |

Before enabling any candidate, reproduce a reference experiment, inspect code
and licence, define supported task/input/output combinations, test sparse and
unequally censored groups, and freeze tuning before final evaluation. Mathematical
results under assumptions, implementation tests and clinical validation are
separate evidence. The current baseline-only capability gate remains appropriate
until those requirements are met.
