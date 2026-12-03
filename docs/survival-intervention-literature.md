# Survival intervention literature: follow-up review

The [1 November cross-task assessment](nonbinary-posthoc-literature.md) adds
multiclass/regression comparisons and a closer CSD review, including its specific
concordance result and the effect of repairing non-monotonic curves. The
[dataset-only proposal](dataset-only-audit-proposal.md) describes a complementary
follow-up and censoring audit without predictive model fitting.

> Implementation update, 1 November 2026: see [task-flows.md](task-flows.md) for the four native task flows and capability gate. Source-specific provenance and literature assessments below retain their original dates; nonbinary fairness interventions remain disabled.

Reviewed 30 October 2026. This expands the initial
[survival assessment](survival-fairness-assessment.md). The conclusions below
distinguish papers reviewed for method details from abstracts screened for
future work. No external research code was executed or imported, and no
intervention was implemented or benchmarked in this task.

## Most direct counterpart to an existing toolkit method

Zhao and Ng's ECML PKDD 2023 paper, section 3.2, averages a fitted survival
function over sensitive-attribute values drawn from a reference population.
Its postprocessed prediction is the mean of S(t|x,a_i). The survival model is
trained with censoring; the averaging step uses its predictions. This is a
close conceptual counterpart to empirical counterfactual averaging.
[Paper, section 3.2](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2023/ads_demo/lncs14174449.pdf),
[authors' EquiSurv repository](https://github.com/noorazhaoz/EquiSurv).

Engineering assessment: this is a strong first model-access prototype. Replace
binary predict_proba calls with survival-curve or horizon-risk predictions.
Use fixed nonnegative reference weights summing to one; averaging valid
survival curves with those weights preserves their bounds and monotonicity.
Freeze the reference distribution from development data. A prediction-only
file needs counterfactual curves/scores to support this, not just the observed
patient score. A base model that never uses the sensitive attribute may give
identical counterfactual curves and no intervention effect.

Removing direct dependence on the observed attribute at fixed x does not
prove marginal demographic parity: x distributions can differ between groups.
It also does not establish causal fairness or fix informative censoring.
Evaluate calibration, discrimination, policy utility and group disparities
after averaging. These are implementation recommendations, not additional
guarantees claimed by that paper.

## Calibration and multicalibration candidates

| Work | Reviewed contribution | Toolkit implication |
|---|---|---|
| [Ye & Li, arXiv v4, July 2025](https://arxiv.org/html/2405.15948v4) | Jackknife pseudo-observations are calibration responses for survival probability/RMST; a boosting auditor uses calibration and validation sets. Pseudo-observations can leave [0,1] and vary non-monotonically over time. | Relevant to subgroup calibration, but requires a survival-specific calibration path and assumptions; ordinary binary MCBoost cannot simply consume event flags. Bound/curve repair must be validated rather than silently clipping the statistical targets. |
| [CSD, Qi et al., ICML 2024](https://proceedings.mlr.press/v235/qi24a.html) | Model-agnostic survival-distribution calibration through conformal regression, with discrimination results under the paper's setup. | Candidate for curve/quantile inputs and a held-out calibration cohort; do not advertise universal EO or every horizon's AUROC preservation. |
| [CiPOT, Qi et al., NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/9c8df8de46c1a1b39b30b9f74be69c02-Abstract-Conference.html) | Uses survival probability at observed time for marginal/conditional distribution calibration. | Conditional calibration is relevant to subgroup reliability but is not the same target as equalized odds. Further implementation/assumption review required. |
| [KSP, Park et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2328055904782718472d4583a199eb79-Abstract-Conference.html) | Abstract screened: KS-based post-hoc survival calibration, avoiding discretization/KM estimation in its formulation. | Add to the calibration research shortlist; the abstract does not establish protected-group parity or justify a drop-in toolkit adapter. |

For the Ye/Li method, covariate-dependent censoring requires the appropriate
conditional assumptions and censoring-weighted pseudo-observations. The
paper's source/target shift conditions also matter; multicalibration does not
solve arbitrary changes in survival or follow-up mechanisms. Test curve
coherence and the effect of any repair separately from calibration error.

## Other survival fairness work and evidence maturity

[FAST (Do et al., 2023)](https://proceedings.mlr.press/v219/do23a.html),
[survival DRO (Hu & Chen, 2024)](https://jmlr.org/papers/v25/23-0888.html), and
[CMIA (Xie & Ge, 2025 preprint)](https://arxiv.org/abs/2502.02567) address
survival fairness during learning or through outcome augmentation/regularized
objectives. They inform appropriate targets, but are not implementations of
the current post-hoc classification wrappers. Survival DRO is particularly
different from enumerating sensitive inputs at inference.

A [Zhao & Ng ensemble postprocessing preprint](https://arxiv.org/abs/2603.18838)
was revised 14 October 2026 and reports experiments including survival. It was
screened at abstract level here. Treat it as a follow-up candidate requiring
full algorithm, censoring, code/licence and reproduction review; it is not
release-ready evidence for a new backend.

## Fixed-horizon decisions: what censoring changes

For an event-probability decision at tau, DP is a selection-rate constraint
and can be estimated from the full validation score/group cohort without
knowing event outcomes. It does not equalize prognosis or guarantee benefit.

EO, specificity floors, PPV and utility require event status at tau. Early
censoring is unknown status, not a negative label. A compatible policy needs
IPCW or justified pseudo-outcome fitting and evaluation. Scoring a classifier
policy with IPCW afterward does not make its original unweighted fitting
censoring-aware. Current toolkit threshold fitting takes classification
arrays, and must be extended or wrapped with validated weighted estimators.
[Survival metrics documentation](https://scikit-survival.readthedocs.io/en/stable/api/metrics.html).

Deferral rules can operate on horizon risk, but their estimated error signal
and retained-only evaluation need the survival target. Always report overall
and group coverage and evaluate the deferred subgroup; apparent improvements
can come from changing who is assessed. Clinical review outcomes are not
implied by a model's rejection rule.

## Proposed prototype order and gates

1. Baseline survival audit and fixed-horizon global decisions with no fairness
   intervention. Verify no-censoring reduction to classification metrics.
2. Fixed-horizon DP policy and empirical survival-curve averaging as separate
   examples; enforce their different data/model-access requirements.
3. Deferral with a prespecified signal and group coverage, then a validated
   IPCW EO/floor optimizer. Require adequate censoring support and uncertainty.
4. Survival recalibration/multicalibration, with a dedicated calibration split
   or justified cross-fitting and monotonic-curve checks.

For each candidate: document its estimand and assumptions, reproduce a public
baseline, compare with an unchanged model, freeze tuning before test, check
unequal-censoring simulations, record unavailable/failed methods explicitly,
and verify that any claimed constraint is achieved on its fitting data.
External-site constraint transport is an evaluation question, not guaranteed.

The downloaded SUPPORT2 180-day horizon offers a fully observed status check;
FLCHAIN and synthetic unequal-censoring scenarios exercise censored outcomes.
Prediction-time alignment and zero-duration policies must be settled first.
