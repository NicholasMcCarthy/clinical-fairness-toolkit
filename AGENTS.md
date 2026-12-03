# AGENTS.md — Clinical Fairness Toolkit

CFT 0.4.0 provides local task-aware clinical fairness audits. Keep native target
semantics distinct from the retained binary research engine. No deep learning.

## Environment and commands

- Use the `cft` conda environment: `C:/Users/Nick/anaconda3/envs/cft/python.exe`.
- Core dependencies are in `pyproject.toml`; do not introduce a requirements.txt.
- Optional `survival` uses compatible lifelines/scikit-survival and pandas <3.
  The existing isolated `output/public_survival_coxph_20261030/.venv` has these.
- CLI: `python -m cft.cli report --config configs/tasks/TASK.yaml`.
- Benchmark: `python -m cft.cli benchmark --config configs/benchmarks/TASK.yaml`.
- TASK is binary, multiclass, regression or survival. `--dry-run` validates plans;
  `--skip-existing` resumes. Task matrices run serially; legacy research matrices
  retain the prior parallel engine.
- UI: `python -m streamlit run src/cft/demo/app.py`.
- Tests: `python -m pytest tests/`; public downloads are not required for tests.
  Run optional survival tests in the survival environment as well.

## Architecture

- `tasks.py`: canonical task aliases, model choices, core clinical datasets and
  curated method capability gate. Validation means software tests, not clinical
  validation. Unsupported methods must not be silently substituted with baseline.
- `runtime/task_benchmark.py`: separate task plans, standard reports per
  dataset/model/seed, status manifests and task-specific results/index.
- `runtime/task_audit.py` and `datasets/task_data.py`: native multiclass/regression
  targets, grouped splits, task metrics and standard evidence reports.
- `reporting/survival.py`: optional CoxPH and survival-forest baseline audits with
  censoring-aware metrics. Event/time values are never coerced into binary labels.
- `reporting/evidence.py`, `render.py`, `plots.py`, `pdf.py`: shared standard report
  and optional same-HTML PDF export. Preserve hybrid Consolas/blue supplied text.
- `demo/task_app.py`: default clinical workspace invoking the same CLI report
  service; generic collapsed context and full config save/load.
- `runtime/run.py`, `runtime/benchmark.py`, `methods/catalog.py`: retained binary
  research engine and full experimental method catalog. Do not hardcode its count.
- `demo/engine.py`: legacy binary research UI engine, intentionally retained.

## Required boundaries

- Fit preprocessing/model on train only; fit binary thresholds/interventions on
  validation only. Never select models or interventions using test results.
- Preserve existing frozen binary `DatasetSplit`, parquet and result interfaces.
  Native nonbinary targets bypass the binary processed cache.
- Multiclass, regression and survival default to baseline only. New interventions
  require explicit task contract, references, tests and capability updates.
- Distinguish executed, missing_dependency, incompatible and failed states. Retained
  optional binary research wrappers may have legacy fallbacks, but they are not in
  the curated clinical surface.
- Keep sensitive/audit fields separate from predictors in native baselines. Binary
  `features.audit_only` retains group metadata without feeding it into the model.
- Group repeat hospital encounters by patient and MEPS expenditure by household.
  Survival requires one record per patient; no implicit time-varying model.
- Heart Failure follow-up `time` must not be a baseline predictor. Rebuild old
  processed caches when using the corrected clinical loader.
- Censoring is not permanent event absence. Horizon metrics require censoring
  support and stated assumptions. Rank scores are not event probabilities.
- DP/EOpp/EOdds are not generic regression error metrics. Multiclass rates are
  class-specific; do not independently threshold classes without a joint rule.
- Small groups and zero denominators remain explicit; do not replace undefined
  subgroup rates with zero. Retained-set metrics do not measure deferred outcomes.
- Seeds must reach all stochastic models/splitters. Config, input provenance and
  software version must accompany evidence. Avoid inventing approvals or clinical
  applicability declarations.

## Defaults and historical artifacts

Primary clinical datasets and model rationale are in `docs/task-flows.md`. General
fairness data remain usable, but not in primary suites. Previous broad default and
publication matrices live in `configs/benchmarks/research/`. Historical studies,
figures and counts must not be relabelled as results from the new task suites.
Data and generated outputs remain ignored. The old detailed contributor guide is
retained as historical background in `docs/archive/AGENTS-binary-research.md`.
