# Clinical Fairness Toolkit

Configuration checks: `cft validate-config analysis.yaml --execution` validates
static bindings without loading a model or fitting anything. See the
[versioned modular config contract](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/modular-configuration-contract.md) and
[clean-install release acceptance checks](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/release-acceptance.md).

CFT 0.4.0 produces retrospective clinical fairness audits and standard evidence
reports for binary classification, multiclass classification, continuous regression
and right-censored survival. The default suites use clinical and healthcare data.
General fairness datasets and the historical binary research engine remain available.

The CLI and default Streamlit clinical workspace use the same report service and
modular configuration. A useful baseline report does not require an intervention.
An intervention is enabled in a default flow only when its task contract is
implemented and software-tested. This is not clinical validation or certification.

Optional native comparisons now include joint multiclass post-processing,
regression distribution repair and prediction intervals, and censoring-aware
survival calibration. Baseline remains the default. See the
[method contracts and pinned reference code](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/native-postprocessing.md)
and [0.4.0 release notes](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/release-0.4.0.md).

Complete source-context examples for all ten clinical task/dataset pairings are
in `configs/datasets/`. Optional research comparison profiles are in
`configs/comparisons/`; both use the same modular config as the CLI and web app.

## Install

Use Python 3.10–3.12. The distribution is named **clinical-fairness-toolkit**;
the Python import and CLI remain `cft`. For a released version:

```powershell
python -m pip install "clinical-fairness-toolkit[plots,demo]"
```

For the first upload and TestPyPI checks, see the [PyPI release guide](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/pypi-release.md).
Local development can use a checkout or built wheel. Tested with Python 3.11,
scikit-learn 1.4.2 and a compatible isolated survival environment.
`pyproject.toml` is the dependency source. Optional survival bounds deliberately
retain compatibility with the core scikit-learn <1.5 constraint.

```powershell
python -m pip install -e .
python -m pip install -e '.[plots,demo]'
# Binary MEPS source preprocessing:
python -m pip install -e '.[aif360]'
# Optional survival models/metrics and matching HTML-to-PDF export:
python -m pip install -e '.[survival,pdf]'
```

Use a fresh environment when installing optional survival packages. PDF export
additionally needs WeasyPrint's platform font/graphics libraries. On Windows,
the exporter supports the GTK3 runtime at `C:\Program Files\GTK3-Runtime Win64`;
other installations can use WeasyPrint's platform setup. Linux needs Pango and
installed fonts. The installed entry points are `cft` and `cft-app` (the latter
binds to localhost by default).

## Four independent clinical task suites

| Task | Core datasets | Models | Default interventions |
|---|---|---|---|
| Binary | Diabetes 130-US Hospitals, Heart Failure, SUPPORT2 hospital mortality, MEPS utilization | Logistic regression, histogram gradient boosting | DP/EOpp thresholds, minimum-sensitivity threshold, uncertainty deferral |
| Multiclass | Original three-class diabetes readmission, HCV diagnostic categories | Multinomial logistic regression, histogram gradient boosting | Baseline audit only |
| Regression | Diabetes progression, MEPS annual expenditure | Ridge, histogram gradient boosting; MEPS also Tweedie | Baseline audit only |
| Survival | SUPPORT2 day-three landmark, FLCHAIN | Penalized CoxPH (lifelines), random survival forest (scikit-survival) | Baseline audit only |

Each suite has one config and separate outputs. Every dataset/model/seed combination
produces a standard report; baseline is always included. The default plans contain
24 binary, 12 multiclass, 15 regression and 12 survival reports (three seeds;
two models per dataset, plus the MEPS Tweedie example).
Unavailable optional backends are recorded as `missing_dependency`; failed runs are
recorded separately and cause a nonzero exit. They are never counted as baseline
successes. The task runner executes reports serially. Legacy research matrices
retain their existing parallel worker implementation.

```powershell
python -m cft.cli benchmark --config configs/benchmarks/binary.yaml --dry-run
python -m cft.cli benchmark --config configs/benchmarks/binary.yaml
python -m cft.cli benchmark --config configs/benchmarks/multiclass.yaml
python -m cft.cli benchmark --config configs/benchmarks/regression.yaml
python -m cft.cli benchmark --config configs/benchmarks/survival.yaml
# Resume a task suite:
python -m cft.cli benchmark --config configs/benchmarks/regression.yaml --skip-existing
```

`python -m cft.cli benchmark` defaults to the binary clinical suite. PowerShell:
`./run_benchmark.ps1 -Task regression -DryRun`. Bash: `./run_benchmark.sh survival`.
`run_results.sh TASK` resumes the corresponding task and refreshes its index/results.

Each `outputs/tasks/TASK/` contains `plan.json`, `results.csv`, `manifest.json`,
`index.html` and per-dataset/model/seed report directories. Results columns remain
task-specific: regression errors are not merged into binary AUROC columns.

## One standard report

```powershell
python -m cft.cli report --config configs/tasks/binary.yaml
python -m cft.cli report --config configs/tasks/multiclass.yaml
python -m cft.cli report --config configs/tasks/regression.yaml
# Optional matching PDF:
python -m cft.cli report --config configs/tasks/regression.yaml --pdf
python -m cft.cli report --config configs/tasks/survival.yaml
python -m streamlit run src/cft/demo/app.py
```

The default clinical workspace has task-appropriate datasets/models, optional CSV
input, generic collapsed study-context/attestation fields, full-config save/load,
and standard HTML download. Optional PDF export prints the same HTML design.
All four tasks can audit frozen fitted models or prepared prediction CSVs through
the same clinical workspace and CLI. No preprocessing/model fit occurs in that
workflow. See [minimal input contracts and commands](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/external-inputs.md).
Only load trusted pickle/joblib files: explicit acknowledgement is required.
All four tasks also support dataset-only descriptive audits and partial reports
when outcomes, predictions or other evidence are missing. Values carry explicit
availability reasons and usable-record counts; see [partial/descriptive workflows](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/partial-reports.md).
[Eight synthetic HTML/PDF examples](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/examples/partial_reports/index.html) demonstrate these contracts separately from the clinical benchmark suite.
The separate **Binary research lab** retains its earlier research tools.

A report folder contains HTML, evidence JSON, the resolved config and framework
maps. Native multiclass/regression flows also save held-out predictions and
partition membership. Survival adds horizon-risk predictions and model diagnostics.
Consolas template body text, conventional headings and blue supplied context are
retained. Framework evidence maps distinguish computed results, declarations and
items requiring human appraisal; they do not establish guideline compliance.

## Data preparation and interpretation

HCV downloads from UCI when first used; diabetes progression is bundled with
scikit-learn. The multiclass hospital adapter uses the original UCI readmission
labels and keeps all encounters of a patient in one partition. It never reads a
binarized processed cache. MEPS expenditure downloads the AHRQ HC-251 Stata file,
retains positive person weights, and groups partitions by household. Its default
small demographic predictor set is an exploratory contemporaneous spending model,
not an established clinical-need or prospective expenditure model.

The binary MEPS loader uses AIF360 panels 19–21 with workspace-local AHRQ inputs;
this differs from the 2023 expenditure regression input. The clinical loader can
fetch its public raw input without writing dependency-owned files. SUPPORT2 and
FLCHAIN survival sources can be prepared:

```powershell
python scripts/download_public_survival_datasets.py
```

The Heart Failure default forces a processed-cache rebuild: follow-up `time` is
excluded from baseline predictors. Its recorded death flag is not a uniform
fixed-horizon mortality target. SUPPORT2 binary uses **in-hospital `hospdead`**;
its survival configuration uses duration/event data with an explicitly documented
landmark. Censoring must not be converted into a permanent negative outcome.

Read [task flows and model rationale](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/task-flows.md),
[custom inputs](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/custom_datasets.md), [dataset assessment](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/public-multiclass-regression-datasets.md)
and [survival sources](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/public-survival-datasets.md).

## Retained research resources

Adult, COMPAS, German Credit, Bank Marketing, Credit Card, ACS Income and ACS
Employment remain supported downloads/inputs. ACS Health Insurance is an optional
health-access extension outside the four primary clinical binary datasets.
Fairlearn Diabetes Hospital is deprecated as a differently preprocessed version of
the UCI diabetes cohort; do not count it as an independent clinical dataset.
Synthetic scenarios remain useful controls and tests, not patient cohorts.

```powershell
python -m cft.cli download --dataset adult
python -m cft.cli run --config configs/synthetic.yaml --method baseline
python -m cft.cli benchmark --config configs/benchmarks/research/publication_legacy.yaml
```

The full method catalog remains in `methods/catalog.py`. The curated task surface
and capability checks are in `tasks.py`. The `default.yaml` and `publication.yaml`
entry points now select the binary clinical suite; the previous broad matrices are
preserved under `configs/benchmarks/research/`. Historical figures/results are not
relabelled as evidence from the new task suites. `run_results_legacy.sh` retains the
older binary research figure pipeline.

## Testing and documentation

The [committed standard HTML/PDF examples](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/examples/reports/index.html) include
portable saved configs and a manifest. Reproduce them with one script; see
[example build instructions](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/examples/reports/README.md). CI checks the source
tests, wheel/source builds and installed workflows outside the checkout on
supported Python versions, with a separate optional survival/PDF job.

```powershell
python -m pytest tests/
```

Tests use synthetic/local fixtures and do not require downloading public datasets.
Optional survival tests skip when their dependencies are absent. A passing software
test is not validation of clinical usefulness or transportability.

- [User guide](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/user_guide.md)
- [Current status and limitations](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/product_status.md)
- [Task flows, models, metrics and method boundaries](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/task-flows.md)
- [Terminology](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/terminology.md)
- [Current release notes](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/release-0.4.0.md) and [historical 0.3.0 documentation review](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/release-0.3.0.md)
- [Backlog](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/BACKLOG.md)
- [Contributing](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/CONTRIBUTING.md), [security](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/SECURITY.md), [software citation](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/CITATION.cff)
- [Research references](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/related_work.md)

CFT is local research software. Reports and prediction artifacts can contain
sensitive information; their storage and use remain the investigator's responsibility.
The code is MIT licensed; source datasets retain their own terms and attribution.

For the capped intervention suite and external EquiSurv integration, see the [clinical comparison guide](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/clinical-intervention-comparisons.md).

Report warnings and method captions follow the [evidence-driven annotation policy](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/blob/main/docs/report-annotation-policy.md).
