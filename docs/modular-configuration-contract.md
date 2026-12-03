# Modular configuration contract (implemented)

CFT configuration schema **1.0** is shared by report generation, the CLI and the
clinical app. The software version and evidence-bundle version are separate.
The packaged [JSON Schema](../src/cft/schemas/config-v1.json) uses Draft 2020-12.

## Parse, merge, resolve and execute

1. `parse_config` / `read_config` safely parse a **sparse** YAML/JSON document.
   Duplicate keys, executable YAML tags, non-finite numbers, invalid types and
   unsupported versions produce `ConfigurationError` with field paths.
2. Unversioned existing configurations migrate to `schema_version: "1.0"`.
   The historical singular `input` alias migrates to `inputs`; supplying both
   is rejected. Task aliases remain supported. Future versions are rejected.
3. `merge_config(base, fragment)` recursively merges mappings without changing
   either input. Omitted keys preserve existing values; lists/scalars replace.
   Explicit null clears nullable fields; `[]` clears a list. Parsing or merging
   context never injects a model default.
4. `_normalize_config` resolves defaults **after** invocation overrides/merges.
   Report execution then calls `validate_execution` before loading a model or
   fitting anything. Missing evidence and contradictory declarations are distinct.
5. The standard report saves the resolved config. The app downloads the complete
   editable config, preserving supported fields outside its visible controls.

Required object sections cannot be null. Optional narrative sections and column
roles may be null; required numeric settings cannot. Use quoted strings for
calendar dates. Use `extensions` for additional structured metadata; top-level,
input, feature and dataset spelling mistakes are not silently accepted. Model
parameter dictionaries, attestations and declared extension metadata remain open.

Explicit predictor lists are authoritative. Clinical task defaults keep audit
attributes separate from model inputs; the legacy binary research default is
retained for untyped research configurations without a predictor contract.
Conflicting sensitive-feature flags are rejected for native clinical training.

## One file, optional modules

| Section | Responsibility |
|---|---|
| `task`, `seed` | Target semantics and reproducibility |
| `inputs` | Active train/model/predictions/descriptive workflow; evaluation, calibration and censoring-reference bindings |
| `dataset` | Outcome, predictor/audit/identifier/weight roles, event coding, units and data sources |
| `features`, `model` | Predictor/preprocessing specification and model metadata/parameters |
| `threshold`, `method`, `posthoc`, `metrics` | Decision rule, supported methods and evaluation settings |
| `reporting.project` | Intended use, population, setting and decision context |
| `reporting.attestations` | Optional user declarations, without inferred approvals |
| `reporting.report`, `outputs` | Presentation and destinations |
| `extensions` | User-defined metadata that CFT preserves without executing |

A context-only fragment is valid but cannot generate a report without a cohort
binding. It shares the same format as a complete analysis:

```yaml
schema_version: "1.0"
reporting:
  project:
    intended_use: Retrospective audit of a supplied model.
  attestations:
    ethics_approval: null
```

A minimal prediction audit can combine those sections with:

```yaml
task: {type: binary}
inputs:
  mode: predictions
  evaluation_csv: data/predictions.csv
  prediction_column: model_prob
  classes: [0, 1]
  positive_class: 1
dataset:
  label: outcome
  sensitive_attr: Sex
metrics:
  secondary_sensitive: [AgeBand]
  intersectional: [[Sex, AgeBand]]
```

An absent outcome column produces a partial audit, retaining supported prediction
and group comparisons. Missing sensitive roles do not prevent otherwise supported
overall metrics. See [partial reports](partial-reports.md) for all four tasks.

## Invalid versus unavailable

Invalid declarations fail before model loading/fitting: conflicting prediction
representations, target/follow-up fields used as predictors or audit strata,
inconsistent predictor lists, class/column-order contradictions, invalid horizon
settings and invalid split fractions. Executable model loading still requires an
explicit trust acknowledgement. No missing role silently switches an external
audit into a training run.

Missing outcomes, predictions, class semantics, audit attributes or suitable
censoring reference can instead make evidence unavailable. The report keeps
usable records/results and records metric-specific reasons and support counts.
No cohort file means there is no dataset to describe, so execution cannot proceed.
Data-value validation still rejects invalid probabilities/events/durations and
protected split overlap; it does not relabel them as missing observations.

`validate_execution` returns structured `missing_evidence` issues for missing
static roles and raises `ConfigurationError` containing `invalid` issues for
contradictions. Actual CSV support and estimator capabilities are assessed by the
shared report service. A structurally valid document is not proof of executable
inputs, clinical validity or correct user-supplied semantics.

## CLI preflight

```powershell
cft validate-config context.yaml
cft validate-config analysis.yaml --execution
```

The first validates a sparse document. The second also checks static execution
bindings and returns structured missing-evidence roles; neither loads a model,
fits preprocessing or reads patient records. Actual data support is assessed
during report generation. Invalid declarations return exit code 2.

## App and path behaviour

Loading offers **Replace analysis** (default) and **Merge supplied fields**.
Replace does not inherit clinical demo model parameters or declarations. Merge
preserves omitted analysis/context settings. Loading a new document resets the
relevant controls; changing analysis/context invalidates an existing result.
Group identifiers, survival event/duration roles and multiple horizons survive
load/save. Context is optional and collapsed by default.

CLI relative data paths retain their established meaning: relative to the
working directory. App-uploaded files use absolute local cache paths so an
exported configuration can be reused by the CLI from another directory. These
paths are local bindings, not a data bundle: sharing a config or moving machines
requires supplying the files and updating their bindings. Raw data and executable
models are not embedded in the downloaded YAML.

The separate benchmark recipe format (`base` plus `matrix`) remains supported by
`cft benchmark`; each resolved clinical task configuration is validated. The
schema does not treat a benchmark matrix as a single report specification.
