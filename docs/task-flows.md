# Clinical task flows in CFT 0.4.0

The primary CLI and clinical Streamlit workspace share a configuration and standard
report service. Four independent suites preserve the outcome's statistical meaning.
A baseline audit is supported even when no fairness intervention is available.

## Task contracts and defaults

| Config task.type | Models | Outcome | Core datasets |
|---|---|---|---|
| binary | logreg, hgb | Observed binary outcome and predicted event probability | diabetes_uci, heart_failure_clinical, support2, meps |
| multiclass | logreg, hgb | At least three declared outcome classes; one probability per class | diabetes_multiclass, hcv |
| regression | ridge, hgb_regressor | Numeric observed outcome and numeric prediction in stated units | diabetes_progression, meps_expenditure |
| survival | coxph, survival_forest | Observed duration and event/censoring indicator; declared horizons | support2_survival, flchain |

Legacy `classification`/`binary_classification` map to binary;
`multiclass_classification` maps to multiclass; `right_censored_survival` maps to
survival. An unknown task is rejected. Existing binary `DatasetSplit` and parquet
contracts remain intact; nonbinary targets do not pass through the binary cache.

## Model rationale

Regularized logistic regression (C 1, `lbfgs`, max_iter 1000) is a
transparent classification baseline; multiclass uses its multinomial-capable solver.
Ridge (alpha 1) is a regularized linear regression baseline. Histogram gradient
boosting supplies a nonlinear comparison; the native defaults restrict leaf count
and use L2 regularization. These settings are starting points, not tuned optima.
MEPS additionally specifies a scikit-learn Tweedie model and 22 reviewed predictors
for an expected-expenditure illustration. Its matrix uses mean-oriented losses and
weighted RMSE selection, retaining zero expenditure and household partitions. See
[the MEPS example and general regression diagnostics](meps-expenditure-example.md).
Median imputation, scaling and categorical encoding fit training only. The native
multiclass diabetes default uses an explicit compact discharge-time predictor set
instead of one-hot encoding every diagnosis code. Admission-time prediction would
require a different availability-reviewed feature set.

Survival uses L2-penalized lifelines CoxPH (penalizer 0.1) and a scikit-survival
random survival forest (100 trees, minimum leaf size 15). Both require the optional
survival environment for the implemented censoring metrics. The forest supplies
survival probabilities and rank scores; its rank score is not labelled a log hazard.
Cox diagnostics/coefficients are omitted for the forest. XGBoost AFT remains planned:
its interval labels, probability reconstruction and test coverage need a separate
adapter before it can appear as an available backend.

Native multiclass/regression baselines require `features.include_sensitive: false`
and exclude audit columns, identifiers, weights and the target from predictors.
Binary defaults also use `features.audit_only` to retain additional audit attributes
for subgroup analysis while excluding them from the model. Historical research
configs can still explicitly include sensitive model inputs when their methods need
attribute-replacement sensitivity calculations.

## Evaluation and splits

- Binary: AUROC/AUPRC, calibration, threshold rates and DP/EOpp/EOdds gaps;
  intervention rules fit validation only. Deferral metrics concern retained patients
  and must be interpreted with coverage.
- Multiclass: accuracy, macro/weighted F1, log loss, sum-over-classes Brier and macro
  one-versus-rest AUROC when all classes occur in test. Each class has its own
  subgroup rates and gaps. Argmax gives one joint decision; no independent class
  threshold policies are inferred.
- Regression: MAE, RMSE, R-squared when defined, mean outcome/prediction and signed
  prediction-minus-outcome residuals. MAE/RMSE gaps describe error magnitude;
  signed residual gaps describe differential over/underprediction.
- Survival: Harrell/Uno concordance, horizon IPCW AUC/Brier, KM calibration and
  cohort curves, horizon-specific weighted decision rates and group gaps. Earlier
  censoring is not a negative label. Training censoring support is checked.

Ungrouped native data use seed-controlled 64/16/20 splits; multiclass stratifies by
outcome. Repeated diabetes encounters are grouped by patient; expenditure records
are grouped by household. Custom native inputs support `dataset.group_id`.
Survival currently requires one record per patient; repeated/time-varying input is
rejected when a supplied identifier reveals duplicates. The source cohort contract
remains the investigator's responsibility if no identifier is supplied.

Validation is unused in the prespecified nonbinary baseline fit. Optional native
postprocessors fit validation only; no test-set tuning or automatic post-hoc
selection occurs. Overall survival AUC/Brier intervals are
conditional bootstrap intervals. Native multiclass/regression subgroup gaps have
no confidence intervals; small groups and rare class outcomes need caution.
Survey-weighted expenditure point metrics do not supply full design-based uncertainty.

## Method capability gate

`cft.tasks` owns the curated default task surface. The larger binary research method
catalog remains in `methods/catalog.py`.

| Task | Default implemented comparison methods |
|---|---|
| Binary | Baseline and optional group thresholds, sensitivity floor, deferral, three Fairlearn and three AIF360 comparisons; see the capped comparison guide |
| Multiclass | Baseline by default; optional transition LP, FairProjection, OT-DP and attribute-aware LinearPost |
| Regression | Baseline by default; optional Wasserstein/partial repair and group conformal intervals |
| Survival | Baseline by default; optional finite-auditor pseudo-observation multicalibration and CSD calibration |

Full identifiers, fitting contracts, references and incompatibility conditions
are in [native post-processing](native-postprocessing.md). EquiSurv requires
external sensitive-reference curves and remains incompatible with native
audit-excluded source models. Its explicit curve-bundle report adapter is
documented in the [comparison guide](clinical-intervention-comparisons.md). Complete dataset context configs are in
`configs/datasets/`; optional comparisons are in `configs/comparisons/`.

"Validated" means software contracts and tests for the specified task, not clinical
validation, general mathematical proof or a recommendation to deploy group-specific
policies. The new flows reject unvalidated combinations rather than substituting
baseline. An absent optional backend has `missing_dependency`; execution failures
have `failed`; completed runs have `executed`. These states remain in results.

## Run one task

Optional illustrative model selection and binary specificity/NPV/PPV floors are
documented in [Illustrative model tuning](illustrative-model-tuning.md). They are
explicit opt-ins; baseline task defaults remain unchanged.

Each `configs/benchmarks/TASK.yaml` defines one task matrix. `--dry-run` validates
its capabilities and writes a plan without downloading or fitting. `--skip-existing`
reuses completed reports with matching version/config fingerprints. Native task
matrices run serially; `--jobs` is relevant to legacy research matrices only.

A standalone `configs/tasks/TASK.yaml` selects one small representative dataset and
model. `python -m cft.cli report --config ... --pdf` adds optional PDF export from
the standard HTML. The clinical GUI can save/load the full config, enter optional
context, accept a CSV, and invoke the same analysis service. Its binary research
workspace remains separate and retains its earlier score/model input tools.

Framework maps organize evidence; they do not determine compliance or clinical
readiness. The standard output distinguishes calculated results, supplied context
and expert judgments. A common schema does not establish cross-cohort comparability.

## References

- [scikit-learn 1.4 models](https://scikit-learn.org/1.4/supervised_learning.html)
- [lifelines CoxPH](https://lifelines.readthedocs.io/en/latest/fitters/regression/CoxPHFitter.html)
- [scikit-survival evaluation](https://scikit-survival.readthedocs.io/en/v0.23.1/user_guide/evaluating-survival-models.html)
- [Fairlearn postprocessing boundaries](https://fairlearn.org/v0.12/user_guide/mitigation/postprocessing.html)
- [Fair Regression, Agarwal et al.](https://proceedings.mlr.press/v97/agarwal19d.html)
- [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378)
