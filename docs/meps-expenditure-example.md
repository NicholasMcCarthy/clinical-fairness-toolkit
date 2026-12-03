# MEPS expected annual expenditure illustration

The observed target remains MEPS HC-251 `TOTEXP23`: annual total healthcare
expenditure in original US dollars, including zeros. Models estimate its conditional
mean. This is a contemporaneous illustration, not a prospective start-of-year
forecast or a measure of clinical need.

## Sources

- [AHRQ data and codebook](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251)
- [AHRQ documentation](https://meps.ahrq.gov/data_stats/download_data/pufs/h251/h251doc.pdf), sections 2.5.5, 2.5.6 and 2.5.11.
- [scikit-learn Tweedie insurance-claims example](https://scikit-learn.org/1.4/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html).
  We adapt its direct compound Poisson-Gamma GLM strategy, rather than its motor
  insurance data or claim-count/severity product. MEPS `PERWT23F` is a person survey
  weight, not insurance exposure. The Tweedie power is prespecified at 1.5.

## Predictors and cohort

Keep positive full-year weights and group by `DUID`. Source cohort membership and
seed-42 partitions are unchanged: 18,463 records, with 3,569 test records.
The 22 configured predictors are:

- Demographics: `AGE31X`, `EDUCYR`, `HIDEG`.
- Perceived physical/mental health: `RTHLTH31`, `MNHLTH31`.
- Function: `ADLHLP31`, `IADLHP31`, `ACTLIM31`, `WLKLIM31`.
- Diagnosed conditions: `HIBPDX`, `CHDDX`, `ANGIDX`, `MIDX`, `OHRTDX`, `STRKDX`,
  `EMPHDX`, `CHBRON31`, `CHOLDX`, `CANCERDX`, `DIABDX_M18`, `ARTHDX`, `ASTHDX`.

Round-31 fields combine different rounds across panels; ever-diagnosed conditions
can incorporate later interviews. They do not establish start-of-year availability.
Expenditure components, utilization totals, identifiers, `SEX` and `RACETHX` are
not predictors. Derived `AgeBand` is an audit column; its underlying numeric age
is an explicitly declared predictor.

Categorical reserved codes, including structural inapplicability for children, are
retained as distinct categories. Negative numeric measurements are missing.
Imputation, scaling and encoding fit training data only. These choices are recorded
in ordinary config/attestation fields.

## Models and selection

MEPS specifies Tweedie GLM, Ridge and squared-error histogram gradient boosting;
other regression datasets retain their generic two-model defaults. Tweedie is also
available as a general CLI/UI regression model. Dataset matrix entries may specify
their own `models` list. `task.regression_estimand: mean` rejects median/quantile
loss, and default boosting grids preserve the configured loss.

`model.fit_weight_normalization: mean_one` normalizes fitting weights on the fit
partition, making penalties independent of arbitrary survey-weight scaling.
Original weights remain in evaluation and postprocessor inputs. Full complex-survey
uncertainty is not estimated.

When tuning is enabled, three settings per model use a household-grouped inner
training holdout and weighted RMSE (`tuning.scoring: rmse`). Selected models refit
on full outer training; validation fits postprocessors. Test does not select models
or interventions. These examples are exploratory after inspection of earlier test
results, not independent confirmatory validation.

## General regression diagnostics

The shared plot has no dataset-name checks or cost-specific limits. Every regression
report shows full-range observed/predicted outcomes, the same data on signed-log
axes, full-range residuals, and observed/predicted bin means. Signed-log axes retain
zeros and negative values; nothing is clipped or trimmed. Prediction-quantile bins
retain ties and record counts/weight sums. Both bin means use supplied evaluation
weights, otherwise they are unweighted. This diagnostic makes no training-history
or prediction-target assumption.

Native fits also evaluate constant training-mean/median references on the same test
data, with explicit reference-fit provenance. Imported evidence without references
does not invent that history. Development panels remain off by default.

```powershell
python -m cft.cli report --config configs/datasets/regression_meps_expenditure.yaml
python -m cft.cli benchmark --config configs/benchmarks/regression.yaml
python scripts/generate_clinical_example_reports.py --output output/mean_regression_examples --tasks regression --comparisons --tune
```

Updated examples: `output/tuned_clinical_reports_20261103/`. Previous regression
artifacts: `output/meps_model_review_20261103/pre_mean_update/`.
