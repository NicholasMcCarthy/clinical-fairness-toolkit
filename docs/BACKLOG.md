# Release backlog

Updated 3 November 2026. Local issue IDs below track the requested v0.2.0 work.
The 0.4.0 clinical flows and release-hardening changes are implemented; incomplete items below retain
their original issue IDs. See task-flows.md and product_status.md for current behavior. This complements
[product_status.md](product_status.md), not a verified GitHub Issues inventory.
No remote GitHub issues were created during this assessment.

| ID | Priority | Work and acceptance criteria | Depends on |
|---|---|---|---|
| V020-01 | Implemented (schema 1.0) | One modular versioned config and analysis service. Model/data/metrics/context/attestations share the same schema; sparse merges preserve other sections and apply defaults afterward. Preserve legacy YAML through adapters. See modular-configuration-contract.md. | None |
| V020-02 | Implemented under documented contracts | CLI and web support full, partial and dataset-only audits across all four tasks. Missing outcomes/roles retain usable evidence with explicit unavailable metrics and reasons. A config supplies CLI roles. | 01 |
| V020-03 | Implemented under documented input contracts | Viable input combinations and fitted-model adapter. Dataset defaults to LR; config can bind inputs; model+dataset uses existing preprocessing. Reject insufficient/conflicting inputs and row misalignment. | 01 |
| V020-04 | Implemented in clinical UI | Generic optional context/attestation fields are collapsed by default. Analysts supply study-specific declarations. Legacy research UI remains separate. | 01 |
| V020-05 | Partial | Clinical UI saves/loads a full modular config and hydrates generic context fields while preserving other sections. Frozen model/prediction modes are now supported. Versioned document validation, unversioned migration, explicit replace/merge and execution-role checks are implemented. | 01,04 |
| V020-06 | Partial | CLI and clinical UI use the standard HTML report with optional matching PDF export. Legacy binary research lab retains its separate report implementation. | 01,02 |
| V020-07 | Partial | Main task flows enforce a curated method/model capability gate and distinguish executed, incompatible, missing-dependency and failed states. The full optional research catalog retains legacy fallback behavior outside this surface. | 01 |
| V020-08 | Partial | Native duration/event/horizon contracts and optional dependency bounds implemented. Supplied survival-model/curve, event-probability and rank-only inputs are supported. Broader event-process contracts remain open. Binary DatasetSplit is preserved. | 01,07 |
| V020-09 | Implemented baseline | Optional lifelines CoxPH and scikit-survival forest with KM audit evidence use the standard CLI/clinical UI service; preprocessing fits training only. Fitted lifelines/scikit-survival model inputs are supported under the external-audit contract. | 08 |
| V020-10 | P1, partial | Native horizon IPCW AUC/Brier, decision rates, subgroup gaps, effective sample size and conditional AUC/Brier bootstrap intervals implemented and cross-checked against scikit-survival. Conditional censoring models, subgroup uncertainty and larger simulation coverage remain open. | 08,09 |
| V020-11 | Partial | SUPPORT2/FLCHAIN downloaded, configured and integrated in CLI/clinical UI baseline flows. Origin/exclusion rules and leakage exclusions are explicit; clinical validation of measurement availability remains open. | 09,10 |
| V020-12 | Research gate | Survival intervention compatibility and experiments. Fixed-horizon DP/deferral first; IPCW/pseudo-outcome EO/calibration only after estimator validation. No automatic reuse of classification fairlearn/AIF360 policies. | 07,10,11 |
| V020-13 | Partial | Optional scikit-survival forest adapter implemented and tested. Coxnet/XGBoost AFT and other survival adapters remain planned and are not exposed as available. | 08,10 |
| V020-14 | Implemented; CI verification retained as release gate | Release regression checks: preserve patient/split boundaries, separate audit attributes from predictors, prohibit test-set method selection and require explicit trust for executable model uploads. | 01-07 |
| V020-15 | Partial | Native continuous regression baselines and standard error/residual audits implemented, with Ridge/HGB and clinical examples. Group conformal intervals and software-tested distribution repair are implemented; subgroup uncertainty and clinical validation remain open. | 01,07 |
| V020-16 | Partial | Native multiclass probabilities/argmax, class-specific group rates and macro/weighted summaries implemented with logistic/HGB baselines. Supplied predictions and software-tested joint-decision interventions are implemented; uncertainty and clinical validation remain open. | 01,07 |
| V020-17 | P1 | SUPPORT2 CoxPH model tuning and operating-threshold selection. Treat weak discrimination (180-day test AUC 0.577) separately from the fixed 0.20 cutoff producing sensitivity 1/specificity 0. Compare regularization, eligible predictors and justified nonlinear/PH specifications using training-only cross-validation or held-out development data; choose a censoring-aware objective and threshold trade-off before final evaluation. Fit any recalibration on development data only. Retain explicit prediction-origin/leakage review, uncertainty and degenerate-decision warnings. The existing test results have been inspected: label further comparisons on this split exploratory, use prespecified nested validation for internal assessment, and reserve a fresh holdout/external cohort for confirmatory evaluation. Do not promise tuning alone will repair the model. | 09,10,11 |
| V020-18 | Implemented baseline | Healthcare-first adapters/configs cover three-class diabetes readmission, HCV, MEPS expenditure and diabetes progression. Source targets, grouping, predictor timing and audit labels are explicit. Parkinson/student/ACS alternatives remain secondary candidates. | 15,16 |

The version declarations were updated to 0.2.0 on the new branch. The feature
backlog remains open. Proposed design and effort estimates are in
[v0.2.0-plan.md](v0.2.0-plan.md); evidence for the survival research gate is in
[survival-fairness-assessment.md](survival-fairness-assessment.md).

Additional acceptance detail is in
[modular-configuration-contract.md](modular-configuration-contract.md),
[classification-survival-reporting-gui.md](classification-survival-reporting-gui.md),
and [survival-intervention-literature.md](survival-intervention-literature.md).


## Version 0.3.0 delivery update

- Implemented separate clinical binary, multiclass, regression and survival suites,
  with representative standalone report configs and baseline results per model/data.
- Added native multiclass and regression evidence, task-specific models and capability
  gates. V020-15/16 now have baseline adapters; intervention validation and uncertainty
  remain open. V020-18 clinical source adapters are implemented.
- Added optional survival forest beside lifelines CoxPH. Survival interventions and
  XGBoost AFT remain open; neither is silently enabled.
- Implemented the primary clinical GUI task workspace using the shared CLI report
  service, collapsed generic context/attestation fields and full-config save/load.
  Arbitrary schema migrations and native prediction/model input modes remain open.
- Added optional same-HTML PDF export. The legacy binary research lab/report remains
  separately available; broader complete UI convergence is not claimed.
- V020-17 now has an opt-in, one-round inner-training parameter search for all
  eight task/model families, including CoxPH regularisation. This is an
  illustration; operating-threshold selection, fuller model development and
  confirmatory evaluation remain open. Historical test results cannot become
  confirmatory by rerun. See [the tuning protocol](illustrative-model-tuning.md).
- Refreshed authoritative documentation and rewrote the short paper around the toolkit.
  Historical analyses and general fairness matrices retain their original scope.

## Follow up proposals from 1 November 2026

These entries record assessment findings; they do not enable new runtime modes
or intervention methods. Research details and references are in the
[nonbinary post-hoc review](nonbinary-posthoc-literature.md).

| ID | Priority | Proposed work and acceptance criteria | Depends on |
|---|---|---|---|
| V030-01 | P1 proposal | Dataset-only descriptive audit, including groups-only input and optional binary/multiclass/regression/survival outcomes. Use the full eligible cohort, explicit patient/encounter denominators, missingness, intersections and task-appropriate outcome/follow-up summaries. Reuse modular config/context and standard HTML/PDF through CLI/GUI; never invoke predictive training or mitigation. See [proposal](dataset-only-audit-proposal.md). | V020-01,05,06 |
| V030-02 | Research gate | Multiclass postprocessing: reproduce a confusion-matrix LP and assess LinearPost/FairProjection. Preserve a joint decision rule and full class support, record randomization, evaluate achieved constraints and held-out utility. Keep unsupported input combinations explicit. | V020-07,16 |
| V030-03 | Research gate | Regression postprocessing: reproduce quantile/Wasserstein transport and partial parity; report distributional fairness plus MAE/RMSE/residual trade-offs. Assess group-conditional conformal intervals separately, with calibration splits, coverage and interval width. | V020-07,15 |
| V030-04 | Research gate | Extend V020-12 with survival subgroup multicalibration and a curve-calibration comparator. Validate censoring/pseudo-outcome assumptions, conditional censoring support, curve coherence and calibration splits. Distinguish fixed-horizon decisions, distribution calibration and sensitive-input averaging. | V020-10,12 |


## Native post-processing update 2 November 2026

CFT 0.4.0 adds nine optional native report methods and the separate EquiSurv
curve-averaging API. Dataset-only mode was subsequently implemented. The earlier baseline
status statements above describe the 0.3.0 milestone; current implementation
contracts and pinned references are in [native post-processing](native-postprocessing.md).
Regression subgroup plots and ten complete dataset context configs are now
implemented. MEPS expenditure defaults now group by DUID, and SUPPORT2 binary
predictors exclude previous-model scores and later TISS averages.

Remaining work includes conditional-censoring evaluation, survey-design and
subgroup uncertainty, weighted/complex-survey conformal contracts, external
sensitive-reference curve adapters for EquiSurv, broader multicalibration auditor
classes, external clinical validation and the previously recorded development-only
CoxPH tuning. No method is enabled by calling a binary wrapper on a nonbinary target.


### EquiSurv report integration and capped comparisons

Implemented the explicit non-executable external NPZ curve adapter, patient and
origin matching, source-model attestations/hashes and paired source-model baseline.
The ordinary native audit-excluded model is retained. Two public-data CoxPH source
examples accompany the capped all-task reports. Native binary comparisons now
include strict Fairlearn/AIF360 execution states and adjusted-score evaluation for
calibrated EO. Shared training probes and identical-score calibration diagnostics
are reused; generic all-task prediction-CSV adapters remain separate backlog work.

## Release hardening (3 November 2026)

Checkpoint commits were pushed before changes. Separate feature/fix branches cover
package resources/distribution naming, app run isolation, evidence provenance,
trusted model loading, shared external audits and portable public examples.
The integrated branch is `codex/release-hardening`.

Local validation: main environment 336 passed / 13 skipped; optional survival
selection 44 passed. Installed-package and archive checks are recorded in
`docs/release-hardening.md`. CI is configured separately;
repository visibility and PyPI publication have not been changed. Broader report
gaps and the online textbook remain further development, not completed features.

## Partial audits and report review (3 November 2026)

Implemented shared dataset-only and partial reports for binary, multiclass,
regression and right-censored survival in the CLI and clinical app. Availability,
support and reasons are saved with evidence. Eight synthetic standard HTML/PDF
examples and their saved configs accompany the existing 21 clinical examples.
Separate feature/fix branches preserve the release workflow.

See [the report gap review](report-gap-review-20261103.md) for fixed findings and
prioritised remaining work: uncertainty, censoring diagnostics, config validation,
multiclass calibration, richer descriptive/longitudinal audits and clinical utility.
