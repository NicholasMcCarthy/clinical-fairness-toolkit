# Illustrative model tuning and binary rate floors

The 3 November 2026 example runs use one small, prespecified parameter search per
dataset/model. They are an illustration, not a comprehensive model-development or
clinical validation study. Existing baseline-only task defaults are unchanged.

## Generate the examples

From the repository root in the `cft` environment:

```powershell
python scripts/generate_clinical_example_reports.py --output output/tuned_clinical_reports_20261103 --comparisons --max-interventions 13 --tune
```

The optional survival environment is selected by the script; override its Python
path with `--survival-python` if necessary. The existing downloaded public datasets
are required. The output index links to standard clinical HTML reports and their
complete resolved configs. There are ten task/dataset combinations and 21 reports:
two models per dataset, plus a Tweedie model for MEPS. This example allows thirteen binary interventions, including the three
additional floors; baseline is additional. Other tasks retain their curated
interventions. This supersedes the previous ten-intervention limit only for this
illustration. Method states remain explicit when a comparison cannot run.

For an individual report, add the following modular section to its normal config:

```yaml
tuning:
  enabled: true
  rounds: 1
  selection_fraction: 0.2
```

Then use the usual `python -m cft.cli report --config path/to/config.yaml` command.
PDF export remains available through `--pdf` and requires its optional renderer.

## Selection protocol

The outer train/validation/test partitions are retained. Only the outer training
partition enters the parameter search. Its inner fit/selection split is 80/20 by
default. Patient IDs group the repeated-encounter diabetes data; household IDs
group MEPS training data. Native MEPS expenditure also retains its household-based
outer split. Historical binary MEPS outer partitions remain person-row splits;
grouping the inner search does not make those outer partitions household-independent.

Preprocessing is fitted on the inner fit partition, not its selection partition.
Each candidate is scored on the same inner selection observations. After selecting
parameters, preprocessing and the selected estimator are refitted using the full
outer training partition. Outer validation remains reserved for thresholding and
post-hoc fitting. Outer test results never select candidates or interventions.
Supplied regression survey weights enter both fitting and the selection objective.
Group IDs and other audit-only attributes are not predictors.

| Task | Models | Inner selection objective |
|---|---|---|
| Binary | Logistic regression, histogram gradient boosting | Maximise AUROC |
| Multiclass | Multinomial logistic regression, histogram gradient boosting | Maximise macro F1 |
| Regression | Ridge, histogram gradient boosting; MEPS also Tweedie | Configured MAE or RMSE (MEPS: RMSE) |
| Right-censored survival | CoxPH, random survival forest | Maximise Harrell C-index |

Up to three distinct parameter settings are compared: the original setting and two
fixed alternatives. All 21 current example runs compared three settings. Logistic
regression varies `C`; Ridge varies `alpha`; boosting varies
leaf count/regularisation/learning rate while preserving its configured loss.
Tweedie varies alpha at fixed power; CoxPH varies the penalizer; survival forests vary leaf/split support.
The saved candidate table is authoritative for each run. The original wins an
exact score tie. An unchanged parameter choice is a valid search outcome.

Survival selection retains event/time targets and censoring. A better ranking
criterion does not guarantee better risk calibration or sensitivity/specificity at
a particular horizon and decision threshold. This search does not tune that
threshold. It is not nested cross-validation, and a single inner split gives no
precise estimate of parameter-selection uncertainty.

Searches save selected parameters and a `model_search.json` containing the
objective, candidate results, warnings, seed,
inner partition membership and grouping fingerprint. Its `resolved_config.yaml`
saves the selected model and complete candidate dictionaries so that rerunning
does not generate a new grid around the selected setting. Explicit
`tuning.candidates` entries are complete parameter dictionaries, not incremental
overrides. Search evidence is separate from user-supplied context. Standard reports
hide pipeline execution, model diagnostics and parameter-search panels by default.
To display recorded development details, explicitly set:

```yaml
reporting:
  report:
    include_analysis_details: true
```

This display option does not run tuning or infer a training history for a supplied
model. The independent `tuning.enabled` option controls whether the toolkit performs
a search. Config/attestation fields can describe external model development as
supplied context. Basic model specification and audit metrics remain in the report.

## Multiclass diabetes cohort eligibility

The default diabetes multiclass example config excludes the recorded
`Unknown/Invalid` and `Unknown` primary gender categories through
`dataset.exclude_values.gender`. This excludes three records from the downloaded
public source before patient-grouped splitting; all three readmission outcomes are
retained. Source row identities and observed exclusion counts accompany the evidence
and cohort table. User attestations document the policy. Missing race remains an
explicit secondary audit category. Other datasets are not silently filtered; native
task configs may explicitly exclude values in declared audit fields.

## Illustrative binary floors

The comparison profiles in `configs/comparisons/binary_*.yaml` include:

| Method | Parameter | Illustrative target |
|---|---|---|
| `postproc_min_specificity` | `min_tnr` | 0.90 |
| `postproc_min_npv` | `min_npv` | 0.90 |
| `postproc_min_ppv` | `min_ppv` | 0.50 |

These are illustration settings, not clinical recommendations. All three fit a
threshold for each primary sensitive group on validation data, maximising balanced
accuracy subject to the empirical rate floor. The relevant denominator must have
at least five observations. Undefined predictive values cannot satisfy a floor.
If any group has no supported feasible threshold, the method is `incompatible`
with a reason; no closest-but-infeasible threshold or baseline fallback is used.
Inference also requires the sensitive group label.

For example, the full config selects the method in `reporting.methods` and supplies
its settings in the existing modular method-config section:

```yaml
reporting:
  methods: [baseline, postproc_min_specificity, postproc_min_npv, postproc_min_ppv]
  method_configs:
    postproc_min_specificity: {min_tnr: 0.90, min_denominator: 5}
    postproc_min_npv: {min_npv: 0.90, min_denominator: 5}
    postproc_min_ppv: {min_ppv: 0.50, min_denominator: 5}
```

Empirical validation floors are not guarantees for held-out patients or a target
population. Test rates may miss them. Base probabilities remain unchanged, so
AUROC/calibration do not change under these decision-only adjustments; sensitivity,
specificity and predictive values can change. This strict clinical implementation
is separate from the retained legacy research engine's historical floor heuristic.

## Verification

Tests compare floor choices with exhaustive threshold enumeration, check infeasible
and undefined rates, confirm group identifiers are excluded from predictors, and
check that preprocessing/search see only inner training data. Integration tests
verify search reuse across binary postprocessors, invariance to changed outer test
outcomes, and CoxPH/forest standard-report search evidence in the optional
survival environment.
