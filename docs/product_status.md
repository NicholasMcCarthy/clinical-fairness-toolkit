# CFT 0.4.0 implementation status

Reviewed 3 November 2026. The toolkit has four explicit clinical task flows and
separate default suites. This describes implemented behavior, not a promise of
clinical validation. See [release notes](release-0.4.0.md), [task contracts](task-flows.md)
and [remaining backlog](BACKLOG.md).

| Capability | Current status |
|---|---|
| Binary clinical defaults | Diabetes readmission, Heart Failure, SUPPORT2 hospital mortality, MEPS utilization; logistic regression/HGB |
| Multiclass baseline | Original three-class diabetes readmission and HCV; multinomial logistic regression/HGB; class-specific group rates |
| Regression baseline | Diabetes progression and survey-weighted MEPS expenditure; Ridge/HGB regression; group errors and signed residuals |
| Survival baseline | Optional lifelines CoxPH/scikit-survival forest; training-reference censoring metrics and horizon audits |
| Task-specific interventions | Optional native multiclass, regression and survival comparisons; baseline remains the default; incompatible methods rejected. [Contracts and references](native-postprocessing.md) |
| External EquiSurv | Matched-patient NPZ curves from an explicitly declared attribute-aware source; paired source-model baseline in standard report |
| Regression subgroup figures | Native-unit MAE/RMSE point plots and signed residual bias for primary, secondary and intersectional groups |
| Dataset context defaults | Ten complete modular examples and ten optional comparison profiles; institutional declarations remain analyst-supplied |
| Evidence-driven annotations | Data warnings, applied-method metadata and supplied context; unknown pipeline facts remain unrecorded. [Policy](report-annotation-policy.md) |
| Standard report service | Shared by CLI report and default clinical Streamlit workspace; optional same-HTML PDF export |
| Frozen input audits | CLI/app: fitted model or mapped prediction CSV for each task; no refitting, explicit trust gate and separate calibration/reference roles |
| Partial/descriptive audits | All tasks in CLI/app: dataset-only descriptions, outcome-free predictions, explicit unavailable-metric reasons and usable-record support. [Contracts](partial-reports.md) |
| Installed distribution | `clinical-fairness-toolkit`; bundled defaults/profiles; `cft` and localhost `cft-app` entry points |
| Public examples | Standard HTML/PDF and portable configs committed under `examples/reports/`; calculation/export provenance in manifest |
| Context/configuration | Optional collapsed generic fields in clinical UI; full config save/load; model/data/metrics/context in one object |
| General fairness data | Retained as download/input resources and explicit research matrices outside primary clinical suites |
| Legacy binary research UI | Retained separately, including earlier score/model upload and report implementation |
| Per-task benchmark outputs | Plans, task-specific CSV, status manifest, index, and standard reports per dataset/model/seed |

## Limits that remain material

- No clinical validation or certification follows from software capability status.
- Multiclass/regression gaps are descriptive point estimates without subgroup
  uncertainty intervals. Survey-design uncertainty remains open.
- Survival evaluation uses a pooled training censoring reference; stratified pseudo-observation fitting does not establish that reference is valid. Competing risks, delayed entry and time-varying covariates remain outside the native contract.
- Cox diagnostics can fail; default parameters are not tuned optima. SUPPORT2
  development-only tuning remains an explicit backlog item.
- Native training inputs use one CSV and explicit roles/group identifiers.
  Frozen-model/prediction audits require prepared columns and supported prediction
  interfaces. Unknown training history stays unknown. Survival ranks support
  ranking metrics, with probability-dependent evidence unavailable. See [external input contracts](external-inputs.md).
- The shared task service does not replace every legacy binary research interface.
- Optional PDF output requires WeasyPrint plus platform libraries; survival requires
  the compatible optional environment. XGBoost AFT remains planned.
- Historical experiment matrices/results are preserved separately and are not
  evidence from the new default suites. The new runner is serial.

## Configuration and schema

Task aliases preserve older survival configs. Multiclass/regression evidence uses schema 1.2 and survival uses 1.1; partial/descriptive audits use additive schema 1.3;
existing binary evidence and parquet interfaces are retained. Source code version
0.4.0 is used in reports so an older installed editable-package metadata record
cannot silently label a new source report as an earlier version.
