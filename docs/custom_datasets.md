# Custom clinical datasets

A full analysis config contains `task`, `dataset`, `model`, `features`, `metrics`
and optional `reporting.project` / `reporting.attestations` sections. Save and reload
the entire object; context is not a separate incompatible configuration format.

## Multiclass or continuous regression

```yaml
task: {type: regression}  # or multiclass
seed: 42
dataset:
  name: custom
  csv: data/my_cohort.csv
  label: observed_outcome
  sensitive_attr: sex
  extra_attributes: [age_band]
  group_id: patient_id      # omit only for independent patient rows
  predictor_columns: [baseline_measurement, baseline_age]
model: {name: ridge, params: {alpha: 1.0}} # logreg for multiclass
features: {include_sensitive: false}
metrics:
  secondary_sensitive: [age_band]
  intersectional: [[sex, age_band]]
  min_group_n: 30
reporting:
  methods: [baseline]
  project: {intended_use: Exploratory retrospective audit}
  attestations: {}
  report: {output_dir: outputs/my_audit, font_family: hybrid}
```

Run `python -m cft.cli report --config my_config.yaml`. Numeric regression outcomes
are not thresholded; multiclass requires at least three observed classes. Native
baseline adapters exclude target, sensitive/audit columns, group identifiers and
weights from predictors. Explicit predictor lists are required for MEPS expenditure.
`dataset.sample_weight` selects an optional weight column; full survey inference
still requires a survey-aware uncertainty method.

Custom native multiclass/regression input currently uses one CSV, split 64/16/20.
Multiclass stratifies by outcome unless group IDs require grouped splitting. A
training split missing a class is rejected. Missing outcomes are rejected, not
imputed. Only baseline is supported for these task flows.

## Binary classification

The established `dataset.train_csv` and optional `dataset.test_csv` interface is
retained. Supply `label_positive` for a named positive outcome when needed. A single
CSV is split into training, validation and test; supplied train/test partitions
preserve test and carve validation from training. `dataset.group_id` uses grouped
partitions and rejects overlapping train/test IDs. Drop identifiers from predictors.
`features.audit_only` excludes additional audit columns from the binary model while
retaining them for subgroup evaluation. Legacy include-sensitive configurations
remain available for research methods that require them.

Use `task: {type: binary}` for the curated method gate. Omit task only when explicitly
using the legacy binary research surface. The main binary methods are baseline,
thresh_eopp, thresh_dp, postproc_min_sensitivity and deferral_uncertainty. The
standard clinical UI applies the same curated gate.

## Right-censored survival

Use `task: {type: survival}` with dataset `train_csv`, `duration`, `event`,
`sensitive_attr`, explicit numeric `features.predictor_columns`, and `metrics.horizons`
plus `primary_horizon`. Durations and horizons must use identical units. Event 0
means right-censored; event 1 means observed failure. For other codes, supply an
explicit event mapping. Unknown or missing target codes are rejected.

The `configs/tasks/survival.yaml` example provides a complete working configuration.
The current adapter supports one record per patient, baseline numeric predictors,
one event type, and positive analysis duration after an explicit landmark/exclusion
policy. It does not support delayed entry, competing risks or time-varying covariates.
Group IDs revealing repeated patient rows are rejected. CoxPH and survival forest
require the optional survival extra. Baseline is the default; optional survival
calibration methods have separate [task contracts](native-postprocessing.md).

## Other input modes

The standard CLI and clinical GUI support fitted models and mapped prediction
CSVs for all four tasks. See [external input contracts and minimal tables](external-inputs.md).
These inputs are evaluated without native splitting, filtering or preprocessing
fits. Model files require explicit trust. Do not pass continuous outcomes or
multiple class labels to a binary loader, or treat censored time as complete
regression truth. The legacy binary research GUI remains a separate interface.
