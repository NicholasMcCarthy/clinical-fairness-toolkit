# CFT 0.3.0 development release

Updated 1 November 2026. This version makes clinical task-aware audits and standard
reports the primary workflow. It does not claim clinical validation or reproduce
historical mitigation leaderboards.

## Changes

- Four task-specific benchmark configs and representative report configs.
- Core binary suite: Diabetes, Heart Failure, SUPPORT2 hospital mortality, MEPS.
  Non-health datasets remain usable outside the main suite; ACS Health Insurance
  remains an optional health-access extension.
- Native multiclass and regression baselines with linear and nonlinear sklearn
  models, grouped partitions and task-appropriate subgroup/intersectional evidence.
- Optional CoxPH and survival-forest baselines with censored-outcome metrics.
- Curated binary intervention capability gate; baseline only for other tasks.
- Shared standard report service in CLI and clinical UI; optional matching PDF.
- Generic collapsed context/attestations and complete modular-config save/load.
- Corrected Heart Failure predictor leakage and retained general research matrices
  under explicit research paths. Historical results are preserved, not relabelled.

## Documentation review

README, contributor instructions, user guide, custom inputs, methodology, high-level
framing, terminology and current status were refreshed against the source. The
terminology distinguishes multiclass targets from multi-valued sensitive attributes.
Task model rationale, metrics, method eligibility and primary references are in
[task-flows.md](task-flows.md). Public dataset provenance and literature reviews retain
original dates, with implementation-update pointers. Earlier planning documents,
example reports and experiment results are marked historical rather than rewritten
as if they described the new release.

The publication repository's short-paper.tex now describes the toolkit workflow,
contracts, defaults, reporting and limitations. Its benchmark-focused predecessor
is retained separately; the full historical main.tex paper is not rebranded as a
new clinical-suite result. No paper was submitted or published by this change.

## Remaining boundaries

Nonbinary interventions, subgroup uncertainty, full survey inference, conditional
censoring, competing risks/time-varying covariates, general native model/prediction
uploads and XGBoost AFT remain open. Current baselines are not tuned model-development
pipelines. See [backlog](BACKLOG.md) for the SUPPORT2 tuning protocol.

The task benchmark runner is serial. It writes plans, results, status manifests,
links to standard reports and explicit missing-backend/failed states. Resuming checks
config/version and local source hashes for configured/native file inputs; external
source changes still require an intentional source refresh and provenance review.
