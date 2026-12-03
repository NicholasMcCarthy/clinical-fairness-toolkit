# Descriptive and partial clinical audits

Survival prediction tables may declare `inputs.survival_columns` (S(t)) or
`inputs.risk_columns` (event probabilities, 1−S(t)); the CLI also accepts
repeated `--risk-column TIME:COLUMN`. Do not supply both mappings. Evidence is
retained separately at each horizon when some curve cells are missing. Times
outside the supplied curve grid are unavailable, without extrapolation. Overall
prediction/pair coverage uses the primary horizon when specified.

The CLI and clinical app use the same service for binary classification,
multiclass classification, regression and right-censored survival. A missing
observation or role produces a partial audit where useful evidence remains.
Invalid probabilities, contradictory class mappings, unsafe model loading and
known evaluation/calibration overlap still fail validation.

## Dataset-only workflow

Choose **Dataset-only descriptive audit** in the app, or:

```powershell
cft report --task binary --describe --data cohort.csv --outcome outcome --sensitive-attr Sex --audit-attributes AgeBand
cft report --task multiclass --describe --data cohort.csv --outcome diagnosis --sensitive-attr Sex
cft report --task regression --describe --data cohort.csv --outcome expenditure --sensitive-attr Sex
cft report --task survival --describe --data cohort.csv --duration time --event event --time-unit days --sensitive-attr Sex
```

`--dataset-only` is an alias for `--describe`. Outcome and sensitive-column roles
are optional. Without an outcome, representation and column completeness remain
available. Without an audit attribute, overall descriptions remain available and
subgroup evidence is explicitly unavailable. An empty table with headers can
produce a zero-record audit. A missing/unreadable data file remains an error.

The same modular config supports `inputs.mode: descriptive` with
`inputs.evaluation_csv`. Templates are `configs/tasks/descriptive_TASK.yaml`.
Configured `dataset.csv` / `train_csv` can supply the descriptive CSV instead.
No model, preprocessing or intervention is fitted/evaluated in this workflow;
model/calibration inputs in a reused config are not executed.

Reports contain primary, secondary and intersectional representation; missingness
and distinct-value counts; and observed outcome distributions. Classification
shows class counts/prevalence among observed outcomes. Regression shows outcome
means and record quantiles. Survival shows observed event/censoring counts and
duration summaries, with supported optional KM estimates. Censoring is not coded
as a negative outcome. Observed-duration medians are not reverse-KM follow-up.
These are dataset descriptions, not estimates of model equity.

## Partial model/prediction audits

Leave unavailable roles as **Not supplied** in the app. The existing frozen-model
and prediction-CSV commands automatically retain supported evidence:

| Evidence available | Can report | Cannot infer |
|---|---|---|
| Binary probabilities, groups; no outcomes | Selection rates and DP differences | Accuracy, sensitivity/specificity, predictive values, outcome calibration |
| Multiclass probabilities and declared class order; no outcomes | Class-specific selection rates and DP differences | Outcome-conditioned rates, accuracy/F1, probability loss/calibration |
| Regression predictions, groups; no outcomes | Group prediction means/differences | MAE/RMSE, residual bias, R² |
| Survival curves, declared times; no survival outcomes/reference | Predicted horizon risk, selection rates and DP differences | Outcome-dependent IPCW metrics or observed calibration |
| Survival risk ranking plus observed duration/event | Supported concordance; reference/horizon-dependent ranking AUC where available | Event probabilities, probability calibration/Brier or probability-cutoff decisions |
| Class decisions without probabilities | Accuracy and group decision/outcome rates where labels exist | Probability calibration/Brier/log loss |

Examples:

```powershell
cft report --task binary --predictions scores.csv --prediction-column model_prob --sensitive-attr Sex
cft report --task regression --predictions scores.csv --prediction-column expected_expenditure --sensitive-attr Sex
cft report --task multiclass --predictions scores.csv --classes low medium high --probability-columns p_low p_medium p_high --sensitive-attr Sex
cft report --task binary --predictions decisions.csv --outcome outcome --classes no yes --positive-class yes --decision-column decision --sensitive-attr Sex
cft report --task survival --predictions ranks.csv --duration time --event event --risk-score-column score --risk-score-direction higher_risk --sensitive-attr Sex
```

Frozen classifiers without `predict_proba` can use their class decisions. A binary
`decision_function` can support ranking metrics; it is not converted to a
probability. Use `--model-output risk_score` for an explicitly declared numeric
survival ranking interface. A fitted Cox model's log-hazard ranking can be audited
without choosing a horizon. Optional survival dependencies remain optional for
counts/descriptions; their absence is recorded for dependent calculations.

Outcomes and predictions may be missing on some records. Each metric states its
usable-record count. Outcome-dependent statistics use observed outcome/prediction
pairs; selection rates use all usable predictions. A stored pipeline first sees
the supplied features. If it cannot predict incomplete feature records, only
predictor-complete records are attempted, with coverage recorded; CFT does not fit
a replacement imputer. Missingness can bias these conditional comparisons.

For a custom training request with missing/incomplete target roles, CFT returns a
partial descriptive audit explaining why training was not performed. It never
silently fits on a different target or drops unlabeled training records. This
fallback does not bypass native clinical loaders or their eligibility definitions.

## Availability evidence and limits

HTML/PDF tables mark unavailable values and give visible reasons, including
undefined denominators, missing class/horizon definitions, missing reference
support, unsupported method capabilities and absent dependencies. Dataset-only
model metrics are **Not assessed** rather than successful zero values. Small-group
warnings remain. Size-filtered outcome gaps use paired support; selection gaps use
prediction support. Optional small-group gaps remain descriptive and warned.

Evidence JSON `task_analysis.metric_availability` contains `scope`, `metric`,
`attribute`/`group` where relevant, `status`, `reason`, `n_used`, `n_total` and
annotation source/category. Statuses distinguish available, not available and
not applicable. `task_analysis.coverage` records overall coverage; original
records are retained in the descriptions. Metric-estimate `reason` is additive
to the existing evidence schema; partial reports use schema 1.3.

Partial/descriptive audits do not execute intervention comparisons. Requested
methods retain explicit incompatible states; no baseline is substituted under
their names. Complete supported model/calibration/evaluation workflows retain
their existing interventions. Additional survival case/survey weights support
weighted descriptive means/proportions; unsupported weighted survival estimators
are explicitly unavailable. Quantiles are unweighted record summaries, and
survey-design uncertainty is not estimated.

Missing preprocessing/training history remains unverified context. A partial
report is useful evidence of what can be assessed, not proof of clinical validity,
transportability or absence of inequity. See [input contracts](external-inputs.md)
and [annotation policy](report-annotation-policy.md).
