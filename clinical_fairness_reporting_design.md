# Clinical Fairness Reporting and Evidence-Generation Service

## Implementation Design Specification

> Status note (23 September 2026): this is a broad proposal, not an inventory
> of shipped features. See [current status and delivery plan](docs/product_status.md)
> for the reviewed implementation and narrower delivery scope. The current
> experimental entry point is `python -m cft.cli report`; the shared engine,
> suite replay and hosted API remain planned. Retain the `cft` package and
> logreg/hgb built-in training scope for the first unified release.
> Current scope decision: prioritize local Streamlit and CLI; public HTTP
> hosting/API and remote execution are backlog items. Preserve existing
> benchmark results; do not rerun the suite for this work.

**Target project:** `clinical-fairness-toolkit`  
**Primary entry point:** `scripts/generate_fairness_report.py`  
**Intended readers:** implementation agents, maintainers, auditors, clinical AI developers, MLOps teams and API integrators  
**Status:** proposed design  

---

## 1. Purpose

Extend the clinical fairness toolkit with a reproducible reporting pipeline that accepts clinical prediction data, an optional model, and a configuration file, then generates:

1. a baseline clinical-performance and fairness audit;
2. configured inference-time mitigation evaluations;
3. a versioned machine-readable evidence bundle;
4. an HTML report and optional PDF;
5. a framework-specific evidence map aligned with TRIPOD+AI, PROBAST+AI, FUTURE-AI, DECIDE-AI, SPIRIT-AI or CONSORT-AI.

The same reporting engine must support:

- a local CLI;
- the existing interactive demonstration;
- a Python API;
- a hosted HTTP API;
- predefined demonstration datasets and models;
- user data with a default trained model;
- user data with a specified trainable scikit-learn-compatible model;
- user data with an existing trusted model;
- predictions-only evaluation, where no executable model is supplied.

The product should be described as an **evidence-generation and reporting utility**, not as an automated regulatory certifier. Its outputs can demonstrate, support or fail to support individual framework items. They cannot replace methodological, clinical, ethical or legal judgement.

Suggested product description:

> A clinical fairness audit and evidence-generation toolkit for prediction models, decision policies and human–AI workflows, with reporting profiles aligned to major clinical-AI frameworks.

---

## 2. Design principles

### 2.1 One analysis, multiple reporting profiles

All reports must derive from a canonical `EvidenceBundle`. Framework profiles select, organise and explain relevant evidence rather than rerunning framework-specific analytical pipelines.

### 2.2 Separate evidence from judgement

Every framework item must be assigned one of the following evidence classes:

- **computed:** derived reproducibly from supplied data and configuration;
- **declared:** supplied by the user as metadata or an attestation;
- **document-linked:** supported by a referenced protocol, manuscript or external artefact;
- **expert judgement required:** cannot be resolved by software;
- **not assessable:** required information or statistical support is unavailable;
- **not applicable:** explicitly justified as outside the study scope.

The report must never convert these into a single unqualified “compliance score.”

### 2.3 Clinical utility before abstract parity

The default report should prioritise discrimination, calibration, threshold-level errors, clinical utility, coverage and patient impact. Generic fairness metrics may be included, but the toolkit must not imply that demographic parity or equalised odds is automatically the appropriate clinical objective.

### 2.4 No test-set tuning

Threshold selection, recalibration and mitigation fitting must use a designated validation/calibration split. Final estimates must be generated on an untouched evaluation split. Predictions-only mode must either receive separate calibration and evaluation data or clearly mark any same-sample mitigation results as exploratory and optimistically biased.

### 2.5 Uncertainty and support are mandatory

Every subgroup result must include subgroup size, event count and uncertainty where estimable. Small or degenerate groups must be reported as unsupported rather than silently dropped.

### 2.6 Framework alignment, not certification

Every generated report must include:

> This report provides automated and user-supplied evidence aligned with selected reporting and governance frameworks. It does not establish regulatory compliance, conformity, clinical safety or freedom from bias.

---

## 3. Scope

### 3.1 Initial supported task

Version 1 should support binary probabilistic prediction because this covers the present fairness benchmark and allows a coherent treatment of:

- AUROC and average precision;
- calibration;
- Brier score/log loss;
- thresholded decisions;
- sensitivity/specificity and predictive values;
- fairness gaps;
- decision-curve analysis;
- threshold adjustment, recalibration and deferral.

### 3.2 Later extensions

The schema should reserve task types for:

- multiclass classification;
- regression;
- time-to-event prediction at fixed horizons;
- longitudinal/repeated decisions;
- diagnostic-reader and human–AI studies.

Unsupported task/framework combinations must fail explicitly or produce a partial report with an explanation.

### 3.3 Out of scope for automatic determination

The engine must not automatically decide:

- whether a disparity is unlawful discrimination;
- which protected attributes ought ethically or legally to be used in mitigation;
- whether a fairness definition is normatively correct;
- whether an AI system is a medical device or high-risk AI system;
- whether a model is clinically safe or deployable;
- whether a study is fully compliant with a reporting guideline;
- whether a model change requires regulatory reapproval.

It may collect structured declarations and flag questions requiring review.

---

## 4. User workflows and minimum inputs

### 4.1 Predictions-only audit — lowest-friction mode

This is the minimum viable audit and should be the preferred hosted-API mode.

Required columns:

- stable row or patient identifier;
- observed binary outcome;
- predicted probability or score;
- at least one sensitive/stratification attribute.

Conditionally required:

- prediction threshold, or permission to use a configured default;
- split indicator if mitigation is to be fitted and evaluated;
- cluster/site identifier for clustered bootstrap or site heterogeneity;
- time/horizon metadata for prognostic predictions.

Example:

```bash
python scripts/generate_fairness_report.py \
  --data predictions.csv \
  --config configs/tripod_predictions.yaml \
  --output reports/run-001
```

This mode cannot assess feature preprocessing, model fitting, predictor availability or executable-model robustness unless the user supplies additional metadata.

### 4.2 Train-and-audit mode

Required inputs:

- tabular data;
- outcome column;
- feature columns or exclusion rules;
- sensitive attributes;
- split strategy or explicit split column.

If no model is specified, use a clearly documented default logistic-regression pipeline. XGBoost may be an optional default profile only when installed and pinned.

```bash
python scripts/generate_fairness_report.py \
  --data cohort.csv \
  --config configs/tripod_train.yaml \
  --model-spec configs/models/logistic_regression.yaml \
  --framework tripod_ai \
  --format html pdf
```

### 4.3 Trusted pre-trained model mode

Required inputs:

- evaluation data;
- trusted model artefact;
- feature schema and preprocessing contract;
- outcome and sensitive attributes;
- model output semantics.

Local CLI deployments may load `joblib`/pickle only with an explicit trust acknowledgement. The hosted API must not deserialize arbitrary pickle/joblib files. See section 14.

### 4.4 Prospective workflow/human–AI mode

For DECIDE-AI and CONSORT-AI extensions, accept an optional decision log containing:

- encounter/patient identifier;
- model prediction and recommendation;
- model confidence/uncertainty;
- whether an output was available;
- deferral/abstention indicator and reason;
- clinician decision before and/or after model exposure;
- override indicator and reason;
- final action;
- timestamps and latency;
- downstream referral/test/treatment;
- adverse event or clinical outcome where available;
- user role/site/experience metadata where ethically and legally appropriate.

### 4.5 Protocol-only mode

SPIRIT-AI support should allow generation of a protocol-oriented evidence plan without outcome data. It should produce:

- required future data fields;
- proposed estimands and metrics;
- subgroup support/sample-size questions;
- pre-specified thresholds and deferral rules;
- missing-data and multiplicity plans;
- human–AI interaction measures;
- error-analysis and monitoring plan.

It must not fabricate numerical estimates.

---

## 5. CLI interface

Recommended initial interface:

```text
generate_fairness_report.py
  --data PATH
  [--calibration-data PATH]
  [--model PATH]
  [--model-format skops|onnx|pickle|joblib]
  [--model-spec PATH]
  [--predictions PATH]
  [--workflow-log PATH]
  --config PATH
  [--framework tripod_ai,probast_ai,future_ai,decide_ai,spirit_ai,consort_ai]
  [--output DIRECTORY]
  [--format html,pdf,json]
  [--seed INTEGER]
  [--strict]
  [--trusted-model]
```

Rules:

- `--model`, `--model-spec`, and an existing prediction column are mutually exclusive primary prediction sources, except when supplied deliberately for prediction verification.
- `--framework` overrides the framework list in configuration.
- `--strict` turns missing required inputs and statistically unsupported requested analyses into errors; otherwise they become explicit report warnings.
- PDF generation is optional and should be produced from the same HTML/report model, not through a separate analytical path.

Additional subcommands may be cleaner long-term:

```bash
clinical-fairness validate-config --config custom_config.yaml
clinical-fairness inspect-data --data test.csv --config custom_config.yaml
clinical-fairness report ...
clinical-fairness framework-list
clinical-fairness framework-schema tripod_ai
```

---

## 6. Configuration schema

Use versioned YAML validated through JSON Schema or Pydantic. Unknown fields should fail in strict mode.

```yaml
schema_version: "1.0"

project:
  name: "30-day readmission fairness audit"
  run_id: null                  # generated if omitted
  purpose: "retrospective_external_validation"
  intended_use: "Support referral to transitional care"
  intended_users: ["hospital_clinicians"]
  target_population: "Adults discharged after index admission"
  clinical_setting: "secondary_care"
  prediction_horizon: "30 days"
  decision_consequence: "Referral for additional follow-up"

data:
  id_column: patient_id
  outcome_column: readmitted_30d
  prediction_column: risk_score
  decision_column: null
  split_column: split
  calibration_split_values: ["validation"]
  evaluation_split_values: ["test"]
  cluster_column: hospital_id
  time_column: null
  weight_column: null
  positive_label: 1
  feature_columns: null
  exclude_columns: [free_text_note]
  missing_value_tokens: ["", "NA", "N/A", "unknown"]

groups:
  attributes:
    - name: sex
      reference: null
      categories: auto
      rationale: "Known differences in presentation and care"
    - name: ethnicity
      categories: auto
      minimum_n: 50
      minimum_events: 20
      allow_category_pooling: false
  intersections:
    enabled: true
    max_order: 2
    minimum_n: 100
    minimum_events: 20
    max_groups: 30
  continuous_strata:
    - column: age
      bins: [18, 40, 65, 80, 120]
      labels: ["18-39", "40-64", "65-79", "80+"]

model:
  mode: predictions             # predictions|train|pretrained
  type: null
  parameters: {}
  preprocessing:
    numeric_imputation: median
    categorical_imputation: most_frequent
    categorical_encoding: one_hot
    standardize_numeric: true
  probability_method: predict_proba
  positive_class_index: 1

evaluation:
  thresholds:
    values: [0.05, 0.10, 0.20]
    primary: 0.10
    selection:
      method: fixed             # fixed|youden|target_sensitivity|target_specificity|net_benefit
      target: null
      fit_on: calibration
  metrics:
    overall: [auroc, auprc, brier, log_loss]
    calibration: [calibration_intercept, calibration_slope, ici]
    threshold: [sensitivity, specificity, ppv, npv, fpr, fnr, selection_rate]
    fairness_gaps: [tpr_difference, fpr_difference, selection_rate_ratio, calibration_gap]
    clinical_utility: [net_benefit]
  uncertainty:
    method: bootstrap
    confidence_level: 0.95
    iterations: 1000
    unit: patient               # row|patient|cluster
    stratify_outcome: true
    seed: 42
  multiplicity:
    enabled: false
    method: benjamini_hochberg

mitigation:
  enabled: true
  fit_on: calibration
  methods:
    - id: global_recalibration
      family: recalibration
      parameters: {method: logistic}
    - id: equal_opportunity_thresholds
      family: group_threshold
      parameters:
        constraint: true_positive_rate
        tolerance: 0.03
    - id: uncertainty_deferral
      family: deferral
      parameters:
        policy: score_band
        lower: 0.08
        upper: 0.12
  constraints:
    minimum_overall_sensitivity: 0.80
    maximum_coverage_loss: 0.15
    maximum_net_benefit_loss: 0.00
  ranking:
    mode: pareto                # pareto|weighted|none
    objectives: [utility, worst_group_sensitivity, fairness_gap, coverage]
  sensitive_attribute_availability: decision_time

workflow:
  log_path: null
  columns:
    model_available: model_available
    deferred: deferred
    deferral_reason: deferral_reason
    clinician_pre_decision: clinician_pre_decision
    clinician_post_decision: clinician_post_decision
    final_decision: final_decision
    override: override
    latency_seconds: latency_seconds
  metrics: [coverage, deferral_rate, override_rate, disagreement_rate, latency]

frameworks:
  - id: tripod_ai
    report_mode: development_and_evaluation
  - id: probast_ai
    report_mode: evidence_map

report:
  formats: [html, pdf, json]
  include_row_level_output: false
  include_model_card: true
  include_checklist: true
  include_methods_text: true
  include_limitations: true
  redact_small_cells_below: 5
  theme: clinical

attestations:
  ethics_approval: null
  consent_or_waiver: null
  patient_public_involvement: null
  known_health_inequalities: []
  outcome_assessment_consistent_across_groups: unknown
  predictor_assessment_consistent_across_groups: unknown
  protocol_url: null
  registration_id: null
  data_availability_statement: null
  code_availability_statement: null
```

### 6.1 Configuration validation

Validate both syntax and semantics:

- outcome contains exactly two valid classes for binary mode;
- predictions are finite and within `[0,1]` when declared probabilities;
- calibration and evaluation records are disjoint by patient identifier;
- mitigation is not fitted on evaluation data unless explicitly exploratory;
- sensitive attributes exist and have sufficient support;
- thresholds and constraints are internally consistent;
- model feature schema matches supplied data;
- group-specific methods are rejected or prominently warned about when the sensitive attribute will not be available or permissible at decision time;
- repeated rows per patient trigger patient-level rather than row-level resampling by default;
- cluster-aware evaluation is used when configured;
- protected or sensitive fields are excluded from model features unless explicitly allowed.

---

## 7. Canonical evidence model

Implement an internal, serialisable `EvidenceBundle` independent of HTML/PDF rendering.

```text
EvidenceBundle
├── run_metadata
├── software_environment
├── input_provenance
├── study_context
├── data_quality
├── cohort_representation
├── model_provenance
├── overall_performance
├── subgroup_performance
├── disparity_estimates
├── threshold_analysis
├── calibration_analysis
├── clinical_utility
├── mitigation_results
├── selective_prediction
├── workflow_human_ai
├── robustness_heterogeneity
├── limitations_warnings
├── framework_evidence_maps
└── artefact_manifest
```

Every estimate should include, where applicable:

```json
{
  "metric": "sensitivity",
  "value": 0.82,
  "confidence_interval": [0.76, 0.87],
  "group_attribute": "sex",
  "group_value": "female",
  "n": 430,
  "events": 86,
  "threshold": 0.10,
  "split": "test",
  "status": "estimable",
  "method": "patient_bootstrap",
  "warnings": []
}
```

### 7.1 Provenance

Record:

- report and evidence-schema versions;
- toolkit version and git commit if available;
- timestamp and random seed;
- hashes of configuration, data and model artefacts;
- dependency versions;
- prediction source and model class;
- training/calibration/evaluation split definitions;
- applied preprocessing and mitigation parameters;
- whether any user-supplied executable artefact was trusted.

Do not expose raw file paths or hashes that could reveal sensitive infrastructure in public reports; preserve them in the private machine-readable bundle.

---

## 8. Core analytical outputs

### 8.1 Data and representation audit

Compute overall and by group:

- record and unique-patient counts;
- event/non-event counts;
- outcome prevalence;
- missingness in outcome, prediction and features;
- exclusions and unscored cases;
- score availability;
- distribution across sites and splits;
- duplicate identifiers and repeated measurements;
- category support and intersectional support;
- optionally feature distributions and standardised differences.

### 8.2 Predictive performance

Default outputs:

- AUROC;
- average precision/AUPRC;
- Brier score;
- log loss;
- calibration-in-the-large/intercept;
- calibration slope;
- smooth or binned calibration plot;
- clinically configured threshold metrics;
- decision-curve/net-benefit analysis.

Avoid relying on the Hosmer–Lemeshow test as a primary calibration assessment.

### 8.3 Fairness/disparity estimates

Report raw group estimates before gaps. Support:

- differences and ratios relative to a configured reference;
- max–min range;
- worst-group performance;
- equal-opportunity/TPR gap;
- FPR/FNR gaps;
- selection/referral-rate difference and ratio;
- PPV/NPV differences;
- calibration intercept/slope/ICI differences;
- Brier-score gap;
- net-benefit gap;
- coverage and deferral gaps.

The report must explain prevalence sensitivity and incompatibilities among fairness criteria. A small p-value is not a clinical materiality threshold. Allow configured practical-equivalence or non-inferiority margins.

### 8.4 Uncertainty

Use resampling appropriate to the data structure:

- patient bootstrap by default;
- cluster bootstrap for multi-centre data;
- stratified bootstrap for rare outcomes where valid;
- analytical intervals only where their assumptions are documented.

For differences, resample the complete dataset and recompute both groups within each replicate so covariance is preserved.

### 8.5 Small groups

For groups below configured support:

- retain cohort counts;
- suppress unsafe small cells in public reports;
- mark metrics `not_estimable` or `high_uncertainty`;
- do not silently pool categories;
- permit user-declared clinically defensible pooling with an audit trail;
- do not optimise group-specific mitigation on unsupported groups.

---

## 9. Mitigation assessment

The report should compare an unmodified baseline with every configured inference-time method.

### 9.1 Initial supported families

- global and groupwise recalibration;
- fixed and group-specific threshold policies;
- constraint-based post-processing;
- uncertainty/score-band deferral;
- coverage-constrained selective prediction;
- clinical-floor guardrails;
- attribute-flip averaging or swap-to-reference transformations if already supported by the toolkit;
- combinations explicitly represented as ordered pipelines.

### 9.2 Evaluation protocol

For each method:

1. fit/tune only on calibration data;
2. freeze the policy;
3. evaluate on untouched test data;
4. report overall and subgroup estimates;
5. report changes relative to baseline with uncertainty;
6. check configured clinical constraints;
7. report coverage, deferral and affected-patient counts;
8. identify Pareto-dominated configurations;
9. avoid naming a universal “best” method unless the user has supplied an explicit utility function.

### 9.3 Required comparison outputs

- utility–fairness frontier;
- performance and gap changes;
- calibration changes;
- threshold and decision-rate changes;
- coverage/deferral changes;
- constraint pass/fail/indeterminate status;
- number and characteristics of changed decisions;
- subgroup distribution of changed decisions;
- sensitivity analysis over thresholds/configurations;
- residual limitations and operational requirements.

### 9.4 Group-aware interventions

Flag explicitly:

- which sensitive attribute is required at inference;
- whether it is available at decision time;
- missing/unknown-group fallback policy;
- possible legal, ethical and operational concerns;
- whether the policy alters scores, classifications, coverage or escalation;
- whether deployment would constitute a material system change requiring review.

---

## 10. Framework-specific evidence profiles

Framework profiles are mappings from official items to canonical evidence, declarations and unresolved questions. Store mappings as versioned YAML/JSON resources rather than hard-coding them in templates.

### 10.1 TRIPOD+AI profile

**Purpose:** reporting development and evaluation of clinical prediction models.

Relevant evidence generated by the toolkit:

- target population, intended use, users and care-pathway context;
- declared known health inequalities;
- data sources, dates, setting and representativeness metadata;
- eligibility, participant flow, exclusions and missing data;
- preprocessing and data-quality checks by sociodemographic group;
- outcome and predictor definitions and consistency attestations;
- sample-size and subgroup-support summaries;
- complete model/preprocessing specification where available;
- internal/external validation split and differences;
- any fairness approaches and rationale;
- overall and subgroup performance with confidence intervals;
- calibration and decision plots;
- threshold selection and classification rationale;
- model updating/recalibration results;
- fairness, bias, uncertainty and generalisability limitations;
- model, code, protocol and data availability declarations.

Minimum input for useful numerical output: outcome, predictions and sensitive group. Full TRIPOD+AI coverage additionally requires study metadata, participant flow, predictor/outcome descriptions, model specification, protocol/open-science declarations and human-authored interpretation.

Output status should be **aligned evidence for TRIPOD+AI**, never “TRIPOD compliant.”

### 10.2 PROBAST+AI profile

**Purpose:** quality, risk-of-bias and applicability assessment across participants/data sources, predictors, outcomes and analysis.

Toolkit evidence:

- representativeness and selection/exclusion summaries;
- group/site/time coverage;
- predictor missingness and availability across groups;
- outcome prevalence and declared ascertainment consistency;
- sample and event support;
- validation independence and leakage checks;
- handling of missing data;
- performance, calibration and uncertainty;
- heterogeneity and applicability evidence;
- limitations and unresolved concerns.

The toolkit must not assign the final domain or overall risk-of-bias judgement automatically. It may generate signalling-question responses only when directly supported, plus an assessor worksheet with `yes`, `probably_yes`, `probably_no`, `no`, `no_information`, and rationale fields.

### 10.3 FUTURE-AI profile

**Purpose:** trustworthy and deployable healthcare AI across design, development, validation and deployment, organised around fairness, universality, traceability, usability, robustness and explainability.

Toolkit evidence:

- fairness goals, affected groups and observed disparities;
- representative-population and site coverage;
- subgroup and intersectional performance;
- mitigation trade-offs and residual risk;
- external/site/time heterogeneity;
- version, data and policy traceability;
- robustness to missing data, thresholds and distribution shifts where configured;
- workflow/coverage/deferral effects;
- monitoring metrics, alert levels and review triggers;
- user-supplied usability and explanation metadata.

FUTURE-AI is broader than a retrospective metric report. Mark usability, stakeholder participation, legal review, deployment governance and post-market monitoring as declarations/plans unless relevant empirical data are provided.

### 10.4 DECIDE-AI profile

**Purpose:** early-stage live clinical evaluation of AI decision-support systems, including safety, human factors and workflow fit.

Additional required input: prospective or simulated workflow log.

Toolkit evidence:

- eligible participants and actual availability of AI outputs;
- coverage, failure and deferral rates overall and by group;
- input-data quality and missing-input handling;
- clinician pre/post decisions where available;
- adherence, disagreement and override rates;
- reasons for overrides or deferrals;
- time/latency and workload effects;
- performance of model-only, clinician-only and final human–AI decisions;
- subgroup differences in workflow and outcomes;
- error and failure-case taxonomy;
- effect of fallback/escalation pathways;
- changes made to the system during evaluation.

A deferral policy must be evaluated as a human–AI system. Improved performance among covered cases is insufficient if one group is deferred disproportionately or receives inferior fallback care.

### 10.5 SPIRIT-AI profile

**Purpose:** protocol reporting for clinical trials involving an AI intervention.

The toolkit should primarily generate an **analysis-plan and data-requirements appendix**, including:

- AI intervention version and intended use;
- acquisition and handling of input data;
- output/recommendation semantics;
- required user expertise and training;
- planned human–AI interaction and override process;
- planned fallback for unavailable/low-quality inputs;
- pre-specified population groups and fairness rationale;
- primary clinical, utility and fairness estimands;
- threshold and deferral policy;
- subgroup sample-size/precision targets;
- planned missing-data, uncertainty and multiplicity analysis;
- error-case and adverse-event analysis;
- monitoring, update and stopping rules.

Protocol mode may use pilot data to supply planning estimates but must clearly distinguish pilot estimates from trial results.

### 10.6 CONSORT-AI profile

**Purpose:** reporting completed randomised trials of AI interventions.

Additional required input: trial allocation, participant flow, intervention exposure, workflow logs and clinical outcomes.

Toolkit evidence:

- participant flow and missing AI outputs by arm/group;
- actual use of the AI intervention;
- input/output handling and failures;
- adherence, override and human–AI interaction;
- model/system error cases;
- clinical outcomes and adverse events;
- subgroup treatment-effect estimates when pre-specified and adequately supported;
- differential referrals, tests, treatments, latency or resource use;
- deferral and fallback outcomes;
- deviations from planned system/version/threshold;
- distribution of benefit and harm across groups.

The report should distinguish model fairness, decision-policy fairness, human–AI system fairness and clinical outcome equity.

### 10.7 EU AI Act/MDR evidence export — optional later profile

This should be a governance evidence export rather than a reporting-guideline claim. Potential outputs:

- intended purpose and population;
- population/data coverage and bias examination;
- performance specifications and subgroup evidence;
- risk/mitigation/control register;
- residual risks and unsupported populations;
- versioned model and policy provenance;
- monitoring indicators and alert thresholds;
- change-impact summary for inference-time adjustments;
- audit trail and human-oversight declarations.

Do not claim conformity or legal compliance.

---

## 11. Framework mapping resource

Recommended structure:

```yaml
framework_id: tripod_ai
framework_version: "2024"
title: "TRIPOD+AI"
source_url: "https://www.tripod-statement.org/"
items:
  - item_id: "23a"
    title: "Model performance"
    requirement: "Report performance with confidence intervals, including key subgroups"
    applicability: [development, evaluation]
    evidence_paths:
      - overall_performance
      - subgroup_performance
      - calibration_analysis
      - clinical_utility
    evidence_type: computed
    required_for_profile: true
    renderer: performance_section
  - item_id: "14"
    title: "Fairness"
    requirement: "Describe fairness approaches and rationale"
    evidence_paths:
      - study_context.fairness_rationale
      - mitigation_results
    evidence_type: mixed
    required_for_profile: true
```

Each item in the rendered checklist should show:

- official item identifier and paraphrased requirement;
- applicability;
- evidence status;
- report section/page link;
- generated evidence summary;
- user declaration if any;
- limitations;
- required follow-up action.

Use paraphrases in bundled resources unless licensing clearly permits reproducing full checklist text.

---

## 12. Report structure

### 12.1 Common report

1. Cover, run ID and disclaimer
2. Executive summary
3. Intended use and study context
4. Inputs, model and evaluation design
5. Cohort representation and data quality
6. Baseline overall performance
7. Subgroup performance and fairness gaps
8. Calibration and clinical utility
9. Mitigation methods and trade-offs
10. Selective prediction/deferral, if applicable
11. Human–AI workflow, if applicable
12. Robustness and heterogeneity
13. Limitations and unsupported claims
14. Framework evidence map
15. Reproducibility/provenance appendix

### 12.2 Executive-summary language

Avoid categorical labels such as “fair” and “unfair.” Prefer:

- “A sensitivity gap of X was estimated between groups at the configured threshold.”
- “The interval is wide because group Y contained N events.”
- “Method M reduced the estimated gap but reduced coverage by Z.”
- “Clinical acceptability requires review against the stated use and harm model.”

### 12.3 Output artefacts

```text
run-001/
├── report.html
├── report.pdf
├── evidence.json
├── framework_tripod_ai.json
├── framework_probast_ai.json
├── resolved_config.yaml
├── metrics.csv
├── subgroup_metrics.csv
├── mitigation_comparison.csv
├── figures/
├── logs/
└── manifest.json
```

Row-level predictions must be excluded by default. If requested locally, place them in a clearly marked restricted artefact and never include them in a public HTML/PDF.

---

## 13. Python architecture

Suggested modules:

```text
clinical_fairness/
├── reporting/
│   ├── config.py
│   ├── schemas.py
│   ├── evidence.py
│   ├── pipeline.py
│   ├── render_html.py
│   ├── render_pdf.py
│   ├── narratives.py
│   └── framework_profiles/
│       ├── tripod_ai.yaml
│       ├── probast_ai.yaml
│       ├── future_ai.yaml
│       ├── decide_ai.yaml
│       ├── spirit_ai.yaml
│       └── consort_ai.yaml
├── audit/
│   ├── cohort.py
│   ├── performance.py
│   ├── calibration.py
│   ├── disparity.py
│   ├── uncertainty.py
│   ├── utility.py
│   ├── mitigation.py
│   ├── selective_prediction.py
│   └── workflow.py
├── models/
│   ├── registry.py
│   ├── loading.py
│   ├── training.py
│   └── prediction.py
└── api/
    ├── routes_reports.py
    ├── request_models.py
    ├── jobs.py
    └── storage.py
```

Core API:

```python
def generate_report(
    data: DataSource,
    config: ReportConfig,
    model: ModelSource | None = None,
    calibration_data: DataSource | None = None,
    workflow_log: DataSource | None = None,
) -> ReportResult:
    """Run validation, analysis, evidence mapping and rendering."""
```

`ReportResult` should return artefact paths/handles, warnings, evidence summary and job metadata.

---

## 14. Hosted API design and security

### 14.1 Critical rule: do not unpickle untrusted models

Pickle and joblib deserialisation can execute arbitrary code. Therefore:

- hosted API: reject arbitrary `.pkl`, `.pickle` and `.joblib` uploads;
- local CLI: permit only with `--trusted-model` and a warning;
- preferred hosted formats: predictions-only CSV/Parquet, ONNX where supported, or `skops` with an explicit trusted-type allow-list;
- safest hosted training mode: accept a model specification referencing a server-side allow-listed estimator and parameters;
- never accept user-supplied Python import paths or arbitrary code.

### 14.2 Model registry

Allow-listed initial models:

- logistic regression;
- regularised logistic regression;
- random forest, if required;
- histogram gradient boosting;
- XGBoost only through a pinned server-side implementation;
- calibrated classifier wrappers.

Validate parameters against per-model schemas. Reject arbitrary estimator classes and callable objects.

### 14.3 API endpoints

```text
POST   /v1/reports
GET    /v1/reports/{job_id}
GET    /v1/reports/{job_id}/artifacts
GET    /v1/reports/{job_id}/artifacts/{name}
DELETE /v1/reports/{job_id}
POST   /v1/reports/validate
GET    /v1/frameworks
GET    /v1/frameworks/{framework_id}/schema
GET    /v1/models
```

`POST /v1/reports` should accept multipart uploads plus JSON configuration, or references to previously uploaded encrypted objects. Large reports should run asynchronously.

Example response:

```json
{
  "job_id": "rpt_01J...",
  "status": "queued",
  "frameworks": ["tripod_ai", "probast_ai"],
  "created_at": "2026-07-17T14:00:00Z",
  "warnings": []
}
```

### 14.4 Hosted privacy controls

- encrypted transport and storage;
- authentication, authorisation and tenant isolation;
- explicit upload size/row/column limits;
- file-type and content validation;
- malware scanning where applicable;
- no use of uploaded clinical data for product training;
- configurable short retention with automatic deletion;
- immediate deletion endpoint;
- avoid logging row-level data or sensitive column values;
- small-cell suppression in rendered reports;
- signed, expiring artefact links;
- region/data-residency controls if offered;
- audit log of access, processing and deletion;
- document that users remain responsible for lawful data processing and de-identification.

### 14.5 Resource protections

- maximum bootstrap iterations and group intersections;
- maximum number of thresholds and mitigation configurations;
- CPU/memory/time quotas;
- sandboxed model execution;
- deterministic job cancellation;
- reject decompression bombs and malformed tabular files;
- rate limiting and idempotency keys.

---

## 15. Demo integration

The interactive demo should expose the same configuration object as the CLI/API, using a guided form:

1. choose predefined dataset/model or upload data;
2. select input mode: predictions, train model, or trusted supported model;
3. map ID, outcome, prediction, feature, group, split and site columns;
4. define intended use and decision threshold;
5. select framework profile(s);
6. select baseline metrics and uncertainty settings;
7. select mitigation families and clinical constraints;
8. preview validation warnings and statistical support;
9. generate/download report and evidence bundle.

Provide presets:

- `tripod_minimum`;
- `tripod_full_validation`;
- `probast_evidence_map`;
- `future_ai_lifecycle`;
- `decide_selective_prediction`;
- `spirit_trial_plan`;
- `consort_trial_report`.

The demo must state which requested framework items cannot be assessed from the supplied inputs before the analysis runs.

---

## 16. Validation and testing

### 16.1 Unit tests

- metric values against known reference calculations;
- confidence intervals and paired gap bootstrap;
- calibration estimates;
- decision-curve calculations;
- threshold selection only on calibration data;
- mitigation constraint checks;
- small/empty/one-class groups;
- intersection generation limits;
- schema and semantic configuration validation;
- framework item-to-evidence mapping.

### 16.2 Integration tests

- predictions-only report;
- default logistic-regression training report;
- allow-listed XGBoost report;
- trusted local pre-trained model report;
- multiple framework render from one evidence bundle;
- DECIDE workflow log;
- SPIRIT protocol-only report;
- HTML/PDF/JSON consistency;
- API upload, job polling, download and deletion.

### 16.3 Golden reports

Maintain small synthetic fixtures and versioned expected evidence JSON. Avoid pixel-perfect HTML tests; test semantic sections, table values, warnings and framework item links. Render PDFs in CI and verify page production and absence of clipping where feasible.

### 16.4 Adversarial tests

- malicious pickle rejection;
- formula/HTML injection from CSV values;
- path traversal in filenames;
- oversized categories/intersections;
- repeated-patient leakage;
- duplicate IDs;
- NaN/infinite/out-of-range predictions;
- train/test overlap;
- models returning wrong-shaped outputs;
- sensitive information appearing in logs or public artefacts.

---

## 17. Implementation phases

### Phase 1 — core retrospective report

- predictions-only and default logistic-regression modes;
- binary outcomes;
- overall/subgroup performance, calibration, thresholds and utility;
- bootstrap uncertainty;
- existing mitigation methods;
- HTML, JSON and CSV artefacts;
- TRIPOD+AI evidence profile;
- local CLI and Python API.

### Phase 2 — model/API hardening

- allow-listed estimator specifications;
- safe model exchange;
- PDF rendering;
- asynchronous hosted API;
- privacy, quotas, deletion and provenance;
- demo configuration wizard.

### Phase 3 — broader evidence profiles

- PROBAST+AI assessor worksheet;
- FUTURE-AI lifecycle/monitoring outputs;
- site/time heterogeneity and shift monitoring;
- evidence-profile resource versioning.

### Phase 4 — human–AI and trial modules

- workflow log schema;
- coverage, deferral, failure, override and workload analysis;
- DECIDE-AI report;
- SPIRIT-AI protocol/analysis-plan generator;
- CONSORT-AI trial report.

### Phase 5 — governance export

- EU AI Act/MDR-oriented evidence package;
- model/decision-policy change-impact report;
- signed manifests and organisational integrations.

---

## 18. Acceptance criteria for the first implementation

The first implementation is complete when:

1. a user can supply outcome, prediction and group columns and obtain a reproducible HTML and JSON report;
2. a user can omit predictions and train the default logistic-regression pipeline using an explicit split;
3. no mitigation is fitted on the final evaluation split;
4. all subgroup metrics include counts, event counts and uncertainty or an explicit reason they are not estimable;
5. baseline and mitigation results include clinical utility and coverage where relevant;
6. framework items link to evidence and distinguish computed, declared and unresolved content;
7. the TRIPOD+AI profile produces a filled evidence map without claiming compliance;
8. resolved configuration, provenance and artefact manifests are saved;
9. local untrusted model loading requires explicit acknowledgement;
10. the hosted API never deserialises arbitrary pickle/joblib content;
11. the CLI, demo and API all call the same reporting engine;
12. report values match the machine-readable evidence bundle.

---

## 19. Primary references for the implementation team

- TRIPOD+AI statement and expanded checklist: <https://www.tripod-statement.org/>
- EQUATOR TRIPOD+AI entry: <https://www.equator-network.org/reporting-guidelines/tripod-statement/>
- PROBAST+AI: <https://www.probast.org/probast_ai>
- FUTURE-AI: <https://www.bmj.com/content/388/bmj-2024-081554>
- DECIDE-AI: <https://www.nature.com/articles/s41591-022-01772-9>
- SPIRIT-AI: <https://www.bmj.com/content/370/bmj.m3210>
- CONSORT-AI: <https://www.nature.com/articles/s41591-020-1034-x>

Framework mappings must be versioned and reviewed against the official source before release. The toolkit should record the exact profile version used for every report.

---

## 20. Final implementation note

The most important architectural boundary is between **prediction-model evidence** and **clinical-system evidence**:

- TRIPOD+AI can be supported primarily from cohort data, predictions and model metadata.
- PROBAST+AI adds structured methodological judgement.
- FUTURE-AI adds lifecycle, governance and monitoring evidence.
- DECIDE-AI requires live or simulated workflow and human-interaction data.
- SPIRIT-AI defines what should be collected and analysed prospectively.
- CONSORT-AI requires trial exposure, workflow and patient-outcome data.

Consequently, a framework selector should not merely change the title of the same report. It must declare the framework's required evidence, identify what the supplied inputs can support, request additional inputs when available, and mark the remainder as unresolved rather than inferring or fabricating it.
