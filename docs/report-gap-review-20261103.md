# Report gap review — 3 November 2026

## Scope and conclusion

Reviewed the shared renderer, the four task audit services, the CLI and clinical
app, the 21 saved clinical example calculations, and eight new synthetic
descriptive/partial examples. The clinical examples were re-rendered from their
saved evidence, without model refitting or changing historical results. The
synthetic examples test input contracts; they are not additional benchmarks.

The toolkit now supports a useful audit when outcomes, model outputs or some
audit attributes are missing. It remains a descriptive audit and software
evaluation tool. A complete-looking report does not establish clinical validity,
causal equity or suitability for a deployment decision.

## Fixed in this pass

| Finding | Change |
|---|---|
| Missing outcomes or roles prevented an otherwise useful audit | Shared partial/descriptive service for all four tasks, used by CLI and app. Counts, outcome summaries, usable predictions and paired records remain separate. |
| Unavailable results disappeared or appeared as unexplained blanks | Explicit availability records, reasons and calculation support in evidence JSON and HTML/PDF. Undefined values remain unavailable rather than zero. |
| An uploaded model could not predict every record | Existing preprocessing is tried first. Models that cannot handle missing predictors may evaluate the predictor-complete subset, with coverage and a missingness warning. No new preprocessing is fitted. |
| Some survival curve cells or horizons were unsupported | Per-horizon support is retained. No CSV curve extrapolation is applied. Rank-only inputs remain separate from probabilities. Both S(t) and explicitly declared event-probability columns are supported. |
| Complete external survival calculations and HTML used different field names | Shared censoring-aware scoring and consistent horizon rows, including mean risk, KM risk, dynamic AUC and IPCW Brier. Missing values have explicit reasons. Older display-formatted saved evidence remains readable. |
| Duplicate overall metric aliases | Partial reports show one canonical overall metric per quantity. Group-specific rate names remain available in evidence. |
| Small-group badges used a hard-coded threshold | Badges respect configured support; regression error plots use paired-record counts where supplied. Missing outcomes alone do not create a small-group badge. Actual small-group/rare-outcome warnings remain. |
| Dataset-only reports repeated model placeholders and long checklist sections | Compact metric availability, descriptive group summaries and no empty model specification. Framework maps remain available when explicitly requested. |
| External records were described as verified test patients | External metric roles are evaluation/dataset; framework summaries say records. The report does not infer a held-out split or a fitting history. |

Invalid probabilities, contradictory class mappings, invalid observed event/time
values, overlapping declared patient identifiers and untrusted executable model
files still fail validation. Partial reporting is not a licence to silently
repair invalid input. Incomplete auxiliary files do not become training data.
Partial/descriptive workflows do not execute interventions; requested methods
retain explicit incompatible statuses. Complete supported workflows retain
separate calibration requirements.

## Remaining report gaps

Priorities below concern further report development, rather than a claim that
every item must block a clearly labelled software preview.

| Priority | Gap | What is needed |
|---|---|---|
| P1 | Uneven uncertainty coverage | Consistent overall, subgroup, intersection and gap intervals, including intervention comparisons. Specify the estimand and resampling unit; respect patients/households, weights and paired predictions. Existing conditional bootstrap intervals do not cover every result. |
| P1 | Censoring assumptions and support | Better group-by-horizon support displays, censoring-reference diagnostics and conditional-censoring options. Current marginal IPCW/KM results depend on their recorded assumptions; arbitrary censoring-reference transportability is not verified. |
| P1 | Config and input validation | A formal versioned schema, migrations and better pre-run validation of mutually dependent roles. External adapters cover documented prediction APIs, not every model serialization format. Keep missing evidence distinct from invalid declarations. |
| P1 | Release verification | Confirm the hosted platform/dependency matrix after push and conduct a clean-user CLI/app walkthrough. Local tests and an unpacked-wheel smoke test do not substitute for hosted CI or real-user testing. |
| P2 | Multiclass calibration | Joint/class-specific calibration diagnostics and uncertainty, with joint decision semantics. An overall Brier/log-loss value and one-versus-rest group rates are not a complete calibration audit. |
| P2 | Regression interpretation | More configurable units, output-distribution comparisons, tail/quantile diagnostics and decision-specific utility. Partial regression audits expose paired errors and group summaries, but do not yet provide every diagnostic available in complete workflows. |
| P2 | Dataset-only quality assessment | Representation/outcome/missingness tables are implemented. Richer missingness patterns, duplicate/identifier checks, longitudinal description, reference-population comparisons and representation plots remain future work. Prevalence differences alone are not model discrimination. |
| P2 | Clinical utility and deferral | Utility needs a supplied decision/harm model and suitable outcomes. Retained-set performance does not establish outcomes for deferred patients or the workload and benefit of subsequent review. |
| P2 | Intervention evidence | Software execution, feasibility and fairness/performance point estimates are distinct from clinical validation. Broader simulation, external cohorts, stochastic-policy repetition and uncertainty are needed before stronger method claims. |
| P2 | More event processes | Competing risks, recurrent events, delayed entry and time-varying covariates need separate contracts. Current survival audits assume one record per patient and right censoring. Do not encode these settings as permanent binary negatives. |

Clinical default model performance is also not guaranteed. Saved examples are
illustrations: poor discrimination, an unsuitable operating threshold or a
misspecified regression expectation should remain visible in the audit. Further
model tuning belongs to a separate development workflow, not evaluation-set
selection inside a fairness report.

## Verification and examples

The full core suite passed with **373 passed / 16 skipped**; the optional survival
selection passed with **76 passed**. The new app checks exercise all four tasks
in both dataset-only and outcome-free prediction modes. Additional targeted
checks cover incomplete records, unknown roles, decision-only/rank-only models,
frozen preprocessing, per-horizon coverage and invalid-input rejection.

Final targeted core checks passed **114 / 6 skipped** after the last input-role
fix. Unpacked-wheel checks from outside the checkout passed in both core and
optional-survival environments: saved model/prediction equivalence, dataset-only
and outcome-free reports, app startup and matching PDF export. All 29 PDFs were
checked for blank pages and representative pages were visually inspected.

See [input contracts](partial-reports.md),
[eight partial/descriptive examples](../examples/partial_reports/index.html),
[21 clinical examples](../examples/reports/index.html) and
[the release backlog](BACKLOG.md). PDF pagination uses the same HTML and print
stylesheet. Oversized sections may still span pages; headers and rows are kept
together where practical. Hosted CI and publication remain separate actions.
