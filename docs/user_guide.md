# Using CFT 0.4.0

Choose binary, multiclass, regression or survival before choosing a model or method.
The task determines the outcome contract and meaningful subgroup metrics. See
[task flows](task-flows.md) for model rationale and method restrictions.

## Standard CLI reports

From the repository root in a compatible environment:

```powershell
python -m cft.cli report --config configs/tasks/binary.yaml
python -m cft.cli report --config configs/tasks/multiclass.yaml
python -m cft.cli report --config configs/tasks/regression.yaml
python scripts/download_public_survival_datasets.py
python -m cft.cli report --config configs/tasks/survival.yaml
# With the optional PDF dependencies:
python -m cft.cli report --config configs/tasks/regression.yaml --pdf
```

Edit the same config to specify dataset roles, model parameters, audit attributes,
metrics and optional `reporting.project` / `reporting.attestations` fields. These
sections can coexist; an attestation config is not a separate format. Native custom
CSV setup is described in [custom datasets](custom_datasets.md).

Ten [complete dataset configurations](native-postprocessing.md#dataset-configuration-index)
include source-derived context. Ten optional `configs/comparisons/` profiles enable
the implemented task-specific postprocessors; dataset defaults remain baseline-only.

Reports go to the config's output folder. HTML, evidence JSON, resolved YAML and
framework maps are retained together. Native flows additionally save predictions
and partition membership. PDF export uses the HTML print stylesheet; if optional
libraries are missing, HTML still works without `--pdf`.

Standard reports show the model specification and audit results without pipeline or
parameter-search panels. Set `reporting.report.include_analysis_details: true` to
show recorded development details. This display option does not perform a search
or infer the training/preprocessing history of an uploaded model. Supplied context
belongs in the normal config/attestation fields. Actual search evidence remains in
`model_search.json` when a search was performed; see [illustrative tuning](illustrative-model-tuning.md).

Regression plots use a shared full-range/signed-log/residual/binned-means layout,
including evaluation weights when supplied. MEPS uses the original annual expenditure
target, a richer predictor set and an additional scikit-learn Tweedie example; see
[expected-expenditure modelling and general diagnostics](meps-expenditure-example.md).

Multiclass/regression configs can explicitly exclude categories of declared audit
attributes using `dataset.exclude_values`, for example
`exclude_values: {gender: [Unknown/Invalid, Unknown]}`. Exclusions happen before
splitting, retain original source-row identities, and record observed counts in
the cohort table and evidence. The multiclass diabetes example excludes these
gender categories and records the policy in user attestations; its three outcome
classes and the missing-race audit category are retained.

## Local web application

```powershell
python -m streamlit run src/cft/demo/app.py
```

The default **Clinical task audits** workspace selects task, dataset and model.
An optional uploaded config merges into the selected task's defaults. Dataset
context and generic attestations are collapsed by default. Save the full modular
config to repeat the same specifications through the CLI. Custom CSV input exposes
outcome, sensitive, audit and predictor roles. Survival requires duration/event
columns and a horizon in the same time units.

Multiclass/regression/survival default to baseline reports and offer optional
[native comparisons](native-postprocessing.md) under explicit contracts. Optional survival
backends show their missing-dependency reason and cannot execute when absent.
Binary comparisons are limited to the curated software-tested set. **Binary research
lab** preserves the older binary score/model uploads and wider experimental catalog.
That workspace has a different report implementation; use Clinical task audits for
the standard evidence report. The clinical workspace also offers **Audit a saved
model** and **Audit a prediction CSV**, using the shared CLI service across all
four tasks. See [input roles, trust acknowledgement and commands](external-inputs.md).

## Task benchmarks

```powershell
python -m cft.cli benchmark --config configs/benchmarks/binary.yaml --dry-run
python -m cft.cli benchmark --config configs/benchmarks/multiclass.yaml
python -m cft.cli benchmark --config configs/benchmarks/regression.yaml
python -m cft.cli benchmark --config configs/benchmarks/survival.yaml
```

One task per invocation and output directory. Inspect its `results.csv`, status
manifest and `index.html`. Failed runs cause nonzero exit; absent optional backends
are listed explicitly rather than counted as successful baselines. Resume with
`--skip-existing`. General fairness research matrices remain under
`configs/benchmarks/research/`; their old binary figure pipeline is
`run_results_legacy.sh`.

## Interpretation

Read group sizes, event/class counts, metric directions, censoring and coverage
before comparing gaps. An all-positive binary policy can have zero decision-rate
gaps. Regression outcomes retain their units; censored time is not a complete
numeric regression label. A small subgroup gap does not establish fairness or
clinical benefit. Supplied declarations remain declarations, and missing approvals
or human judgments are not inferred by the framework map.
