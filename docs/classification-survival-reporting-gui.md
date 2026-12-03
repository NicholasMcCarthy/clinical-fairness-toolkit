# Classification versus survival: report and GUI requirements

> Historical assessment/example. CFT 0.3.0 task defaults and implemented behavior are documented in [task-flows.md](task-flows.md) and [product_status.md](product_status.md). Statements about planned features or default matrices below describe the original assessment date.

Assessed 30 October 2026. Requirements below extend the existing standard
report; they do not introduce a second report design. Both interfaces must use
the [same modular configuration](modular-configuration-contract.md).

## Shared controls and task-specific controls

| Concern | Classification | Right-censored survival |
|---|---|---|
| Outcome mapping | Outcome column and positive label | Duration and event columns, event-positive coding, units and time origin |
| Score mapping | Positive-class probability; actual decision optional | Survival/event probability at declared horizons, survival curve, or ranking-only score |
| Models | Existing LR/HGB or compatible trusted model | Optional CoxPH first; other installed backends later |
| Threshold | One global or group-specific decision rule | A decision horizon plus its rule; no unlabelled threshold on partial hazard |
| Splitting | Train/validation/test; patient/group boundaries | Same, plus event/time support checks and censoring-reference provenance |
| Calibration | Binary probability calibration | Censoring-aware horizon/curve calibration; no binary fit on event flags |
| Fairness support | Group counts, events and valid denominators | Additionally at-risk counts, censoring, effective sample sizes and supported horizons |
| Method choice | Filter by data/model/score access | Also filter by survival support and estimand; do not expose classification methods as automatically compatible |
| Unknown outcomes | Partial representation/score/DP report | Ranking/probability summaries only unless valid survival targets and reference information are available |

Present task selection near input loading, with config as the authoritative
initial value. Column-name detection can suggest a task but must not silently
override an explicit choice. A **Data & outcome** panel maps roles; a **Model &
predictions** panel adapts to train/trusted-model/predictions mode. Keep
**Dataset context & declarations** optional and collapsed. A single load/save
control round-trips all these sections.

In prediction mode, do not require a training CSV merely to satisfy current
app orchestration. A single file can contain scores, targets and groups. If
several files are used, require a verified row key or documented alignment;
check duplicates and missing joins. Do not infer whether a score is S(t),
1-S(t), hazard or predicted time solely from its numeric range.

Grey out absent optional backends with an installation explanation. Check
actual import/initialization availability, not just module discovery, because
compiled dependencies may exist but fail to load. Keep unavailable PDF export
distinct from unavailable analysis. Changing narrative context should not
retrain a model; changing horizon, model or data should invalidate results.

## One standard report with task-dependent content

| Existing report section | Shared content | Survival-specific requirements |
|---|---|---|
| Executive summary | Explicit evaluation cohort, warnings and key metrics | Named concordance statistic, time-dependent AUC/Brier at a labelled horizon; do not call a survival C-index AUROC |
| Intended use & context | Generic supplied declarations in blue | Outcome, time origin, follow-up/censoring definition and prediction/decision horizons |
| Data & cohort | Data sources, splits, attributes and missingness | Event/censor counts; observed-duration summaries; reverse-KM follow-up summary when implemented; horizon-specific known/unknown support |
| Model specification | Backend, parameters, preprocessing and provenance | Cox PH checks/convergence; baseline survival provenance; AFT distribution/scale where applicable; unavailable diagnostics for prediction-only inputs labelled |
| Overall performance | Utility/discrimination/calibration appropriate to task | Harrell versus IPCW concordance distinguished, cumulative/dynamic AUC, IPCW Brier/IBS; supported time ranges shown |
| Calibration plots | Observed versus predicted quantities | Censoring-aware horizon estimates or survival distribution calibration; raw event flags are not labels at every horizon |
| Subgroup performance & fairness | Marginal/intersectional comparisons and small-n warnings | Horizon-indexed rate gaps, concordance/calibration/Brier disparities, risk-set/event/censor/weight support; missing rates remain unavailable |
| Clinical utility | Consequences and thresholds with caveats | Survival-specific net-benefit estimator with explicit assumptions; suppress until validated rather than reuse ordinary binary DCA blindly |
| Mitigation & trade-offs | Executed method status, baseline, coverage and directional metric colours | Same decision horizon/estimand across methods; censoring-aware rates; adjusted probabilities distinguished from changed decisions |
| Framework map | Applicable computed and supplied evidence | Reuse applicable TRIPOD+AI content; do not assert every study is complete or compliant |
| Limitations & provenance | Inputs, config, environment, assumptions and failures | Censoring estimator/reference, overlap/weight diagnostics, unsupported horizons and site/group ascertainment differences |

Established survival metrics and input requirements are documented in the
[scikit-survival evaluation guide](https://scikit-survival.readthedocs.io/en/stable/user_guide/evaluating-survival-models.html).
The KM model and intervals are documented by
[lifelines](https://lifelines.readthedocs.io/en/latest/fitters/univariate/KaplanMeierFitter.html).

The report should retain a coherent visual structure. Reuse typography,
supplied-text colouring, tables, warning boxes and print CSS. Only include
sections supported by the input, while showing explicit unavailable reasons
for requested analyses. For example, risk rankings allow concordance but do
not magically provide calibrated absolute probabilities or a model formula.

## Fairness display and intervention semantics

Keep the user's current preference: show defined descriptive small-group gaps
with warnings. For survival, n alone is insufficient; also show event counts,
at-risk counts at the horizon, censoring support and effective weighted sample
size. An n>=30 group with no observed horizon events still cannot provide an
ordinary sensitivity estimate. An apparently tiny gap does not establish
equity. Do not fabricate zero rates for missing denominators.

Default plots should compare quantities at the same declared decision horizon:
sensitivity versus DP gap, specificity versus DP gap, and sensitivity versus
EO gap, when estimable. A separate time-profile view can show how a gap varies
across supported horizons. Label whether metrics describe everyone or retained
patients after deferral. If survival curves or risk scores change, recompute
their discrimination/calibration instead of assuming AUROC must stay fixed.

DP at a horizon concerns who is selected, so it can use scores/groups without
outcome labels. EO and clinical floors concern actual event status and need
censoring-aware fitting as well as evaluation. The current threshold engine
does not accept a survival target/weight protocol; a green comparison cell
must not hide that a method was incompatible or a constraint infeasible.

Do not infer a universal best method from test data. Rank within-column
descriptive values as requested, but keep goals, uncertainty and coverage
visible. For multiple horizons, enforce a prespecified policy-selection rule;
do not search the test curves for the most favourable horizon.

## Test and release scenarios

1. Classification LR and prediction-only examples give the same normalized
   evidence through web and CLI, and current legacy commands still work.
2. Both tasks load/save the same config, including partial section overlays;
   attestation edits never erase model settings.
3. Survival with no interventions produces a useful baseline audit. A missing
   optional backend or PDF renderer gives an explicit reason, not a false run.
4. No-censoring synthetic data reduce horizon metrics to binary equivalents;
   unequal-censoring simulations detect naive event-flag bias.
5. Zero durations, one-class groups, near-zero censoring survival, horizon ties,
   out-of-support times, repeated patients and missing group labels are handled
   by explicit policies and regression tests.
6. Curve probabilities are bounded and monotone; time units and risk direction
   are preserved on import/export. Independently fitted horizon repairs are
   checked for incoherent curves.
7. Calibration/policy selection uses validation data. Test outcomes are used
   for the prespecified evaluation, never to choose the best policy/horizon.
8. HTML/PDF share evidence and design. Keep short subgroup tables with charts;
   long tables repeat headers and preserve rows. All report figures must label
   horizon, estimand, cohort and post-deferral coverage where relevant.

See [dataset validation](public-survival-datasets.md) for concrete integration
cases and [survival research](survival-fairness-assessment.md) for estimator
and intervention dependencies. No web or core reporting implementation was
changed in this assessment.
