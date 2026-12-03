# Auditing a saved model or prediction CSV

The clinical app and `cft report` call the same report service. Choose **Train a
baseline**, **Audit a saved model**, or **Audit a prediction CSV** in the app.
The latter workflows evaluate the supplied cohort as provided: they do not split
it, train a model, fit preprocessing, apply native dataset eligibility filters, or
run parameter search. Prepare the cohort first and describe its construction in
the modular configuration. Model training history is not inferred from a file.

## Minimal prediction tables

| Task | Required fields in each evaluation record |
|---|---|
| Binary | Observed outcome, sensitive attribute, positive-class probability |
| Multiclass | Observed outcome, sensitive attribute, one normalized probability per class |
| Regression | Observed numeric outcome, sensitive attribute, numeric prediction |
| Right-censored survival | Positive observed duration, event indicator (1=event, 0=censored), sensitive attribute, survival probabilities S(t) at declared times |

An outcome-free table produces a partial report with supported prediction/group
summaries and explicit reasons for unavailable performance metrics. Dataset-only
descriptive audits are also supported. See [partial reporting](partial-reports.md).
A survival rank score is not an event probability: the rank-only interface retains
supported discrimination evidence without probability/Brier/calibration claims.
Multiclass class order is explicit; ties use the first maximum in that order.
Binary labels other than 0/1 require `positive_class`. For a one-class binary
evaluation table with named labels, declare both `inputs.classes` explicitly.
Missing outcomes and invalid/unnormalized probabilities fail validation. Missing audit values are
reported as `Unknown`; they are not removed. Configure CSV `dataset.dtypes` when
string class codes or identifiers must retain leading zeros.

```powershell
cft report --task binary --predictions predictions.csv --outcome outcome --sensitive-attr Sex --prediction-column model_prob --output reports/my-audit
cft report --task regression --predictions predictions.csv --outcome expenditure --sensitive-attr Sex --prediction-column expected_expenditure --output reports/expenditure
cft report --task multiclass --predictions predictions.csv --outcome diagnosis --sensitive-attr Sex --classes low medium high --probability-columns p_low p_medium p_high --output reports/multiclass
cft report --task survival --predictions predictions.csv --duration time --event event --sensitive-attr Sex --horizons 365 --survival-column 365:s365 --time-unit days --output reports/survival
```

Use `--audit-attributes AgeBand Race` for secondary analyses/intersections, or
configure `metrics.secondary_sensitive` and `metrics.intersectional`. Examples in
`configs/tasks/external_*.yaml` save roles, context and attestations in one file.
Run `cft report --config <file> --pdf` for matching HTML/PDF (PDF extra required).

## Frozen model input

For a prepared dataset that needs a new default baseline, use
`cft report --task regression --data cohort.csv --outcome outcome --sensitive-attr Sex`.
The native training workflow handles splits and train-only preprocessing. Use
`--baseline-model` to select a supported model; survival training additionally
requires explicit predictors, duration/event roles and horizons. A saved complete
configuration remains the preferred reproducible entry point for every workflow.

```powershell
cft report --task binary --model pipeline.joblib --trust-model --data evaluation.csv --outcome outcome --sensitive-attr Sex --output reports/model-audit
```

Models must be fitted and provide `predict_proba`/`classes_` for classification,
`predict` for regression, or `predict_survival_function` for survival. Supported
survival interfaces include lifelines and scikit-survival, including a fitted
scikit-learn pipeline around a survival estimator. Save preprocessing in that
pipeline; do not fit a fresh transformer on evaluation data. Column names are
read from `feature_names_in_`, lifelines coefficients, a CFT bundle's predictor
metadata, or explicit `dataset.predictor_columns` / `--predictors`.

CFT native model bundles retain their fitted preprocessing. New survival bundles
also save log transforms. Older survival bundles require an explicit
`features.log1p_columns` (including `[]` when none were used), or regeneration;
the audit will not guess a missing transform. Transformed arrays without feature
names require an explicit predictor contract. Audit fields used by an existing
model are recorded, not silently removed from that model's inputs.

**Only load files you trust.** Pickle/joblib deserialization can execute code.
Loading is blocked unless `--trust-model`, the app trust checkbox, or boolean
`inputs.trusted_model: true` explicitly acknowledges this. Use compatible model
library versions; executable model files are not portable model specifications.
Prediction CSVs avoid model deserialization.

## Calibration and censoring reference

Baseline reporting requires no intervention/calibration cohort. Requested
interventions without suitable inputs remain explicitly **incompatible**; a
baseline is never substituted under their name. Add a separately prepared
`inputs.calibration_csv` / `--calibration-data` to fit task-compatible methods.
It uses the same outcome, audit and prediction/predictor column contract as
evaluation. Classification thresholds are fixed; evaluation labels never select
them. Configure requested methods and their parameters in the existing reporting
and posthoc sections. Binary adapters currently reject calibration sample weights.

For survival IPCW, supply `inputs.reference_csv` / `--censoring-reference` with
duration/event fields. It is a censoring reference, **not an assertion that the
model was trained on those records**. Without it, censoring-dependent rates,
Brier scores and related gaps are unavailable; curve summaries, selection rates,
Harrell concordance and supported Kaplan–Meier calibration remain possible.
Additional case/survey weights are not supported in this survival adapter.
Survival interventions need both calibration and reference cohorts. Supplied
curve grids are interpolated within support only; methods needing a wider grid
are incompatible rather than extrapolated silently.

Identical partition files and overlapping declared patient/household identifiers
are rejected across evaluation, calibration and reference. Supply
`dataset.group_id` / `--group-id` to check identifiers. Survival requires one row
per declared patient. Without identifiers, distinct file contents do not prove
cohort independence; analysts must document it. Model-training independence
remains user-supplied. Metrics, input hashes, role metadata, resolved configuration
and software version accompany the standard report; training is not rerun.
