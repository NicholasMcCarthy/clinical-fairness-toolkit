# Dataset only clinical audit proposal

Assessment dated 1 November 2026. Proposed workflow; CFT 0.3.0 currently runs
predictive task audits. This proposal does not add a runnable descriptive mode.

A dataset-only audit would be a useful first step in the clinical workflow. It
would describe who is represented, which information is missing, how outcomes
are distributed, and whether follow-up differs between sensitive groups and
their intersections. It could also support a clinical data audit when no
prediction model is planned.

The report should distinguish representation and observed outcome differences
from predictive fairness. A difference in disease frequency or recorded
expenditure is not, by itself, evidence of model discrimination. A sample's
group composition also cannot establish underrepresentation without a stated
reference population and comparable eligibility rules.

## Shared descriptive evidence

The minimum input is a table containing at least one declared sensitive
attribute. Outcomes, scores and predictor columns are optional. For example,
Sex and AgeBand alone are enough for a representation and intersection audit.
Adding an outcome enables the corresponding task-specific descriptive section.

The shared evidence should include:

- Row count and, when identifiers are supplied, unique patients, encounters and
  repeated records. The analysis unit must be explicit; encounter proportions
  and patient proportions answer different questions.
- Each sensitive group's count and proportion, secondary attributes, and
  prespecified intersections. Show missing or unknown attributes explicitly
  rather than silently excluding them from the denominator.
- Missingness in outcomes and selected clinical fields by group, with a visible
  denominator for each result. Invalid values should be distinguished from
  genuinely unobserved values.
- Selected covariate distributions by group, including continuous summaries
  and categorical proportions. Group definitions, units, eligibility rules and
  any supplied category ordering belong in the saved configuration.
- Site, source and collection-period breakdowns where those columns exist.
  Retain provided split labels for inspection; do not create train/test splits
  for a purely descriptive report.
- Small-group and sparse-intersection warnings, including the support behind
  outcome contrasts. A zero denominator produces an undefined estimate, not
  a zero-valued gap.

Use the entire eligible cohort by default. If the data belong to an existing
prediction study, retain its partition provenance: describing a holdout does
not authorize subsequent tuning against its outcomes. Patient clustering and
survey sampling must be respected when estimating uncertainty. Weighted point
summaries alone do not provide survey-design confidence intervals.

## Evidence by task

| Available outcome | Descriptive evidence | Interpretation |
|---|---|---|
| None | Group and intersection counts, proportions, missingness and supplied covariate summaries | Representation and data completeness only. |
| Binary | Known-outcome count, event count, observed outcome proportion, group contrasts and suitable intervals | State the outcome window. Variable-follow-up event flags do not define a common fixed-horizon prevalence or risk. |
| Multiclass | Counts and proportions for every class within each group; class-by-group support; stacked distributions | Preserve all labels and the full composition. A multiclass outcome has no universal positive class. |
| Regression | Outcome units, mean/SD, median/IQR, quantiles, zero values and relevant tails by group | Describe outcome distributions and differences. MAE, RMSE and residual gaps require predictions. |
| Right-censored survival | Event/censor counts, observation durations, censoring patterns, Kaplan–Meier curves, numbers at risk and supported horizon risks with intervals | State time origin, units, endpoint definition and censoring assumptions. Observed event fractions are not horizon risks. |

Binary interval defaults could use Wilson intervals for independent, unweighted
observations. Clustered and survey-weighted samples need an appropriate
alternative. A descriptive contrast should state whether it is an absolute
difference, ratio or standardized difference; it should not be labelled
demographic parity or equal opportunity.

For survival, Kaplan–Meier is a descriptive nonparametric estimator; it does not
require fitting a predictive Cox model. Report 1 minus the survival estimate as
risk only at supported horizons, with numbers at risk and uncertainty. This
requires an appropriate independent-censoring assumption within the analyzed
stratum. Lifelines provides survival estimates and Greenwood log-log intervals:
[KaplanMeierFitter documentation](https://lifelines.readthedocs.io/en/latest/fitters/univariate/KaplanMeierFitter.html).

Distinguish median observed duration from estimated follow-up and median time
to event. Reverse Kaplan–Meier follow-up summaries would be useful, with their
method stated. An unreached median should be reported as unreached, rather than
replaced by the longest recorded duration. Competing events, delayed entry and
repeated time-varying records need explicit contracts; they should not be
silently treated as this first version's single-event, one-row-per-patient data.

For each group, report how much follow-up is documented, how many endpoints
occurred and how many people remain observable at the chosen horizons. The audit cannot infer
unrecorded follow-up dates or establish event-free status from an empty endpoint
field alone.

## One configuration and one report design

Keep analysis mode separate from outcome type. A future descriptive mode should
work with binary, multiclass, regression and survival outcomes, and also allow
outcome-free representation audits. This does not require a fifth outcome type.

Reuse the modular configuration for data paths, column roles, sensitive groups,
intersections, units, cohort definitions, context and attestations. A saved full
configuration can retain its model settings, but those settings must be visibly
inactive in descriptive mode. No model training, threshold fitting or mitigation
should run. A configuration without a model section must also be valid. The
existing normalizer's model defaults therefore need an explicit mode-aware
contract before exposing this feature.

In the GUI, an Analysis mode selector should reveal the relevant data-role
fields. Descriptive mode needs no model selector, operating threshold or
intervention choices. Optional dataset context and attestations should remain
collapsed, generic and compatible with existing full-config save/load. Outcome
selection should be optional; choosing survival reveals duration, event coding,
time origin, units and horizons. The CLI should use the same service and schema.

Use the existing standard HTML design and matching PDF export. Retain supplied
context in blue and the current report typography. The report should identify
itself as a descriptive cohort audit, then show scope, data/cohort, group and
intersection summaries, outcome distributions where available, and limitations.
Hide model-performance, calibration, decision-utility and mitigation sections;
their absence should be explained by the analysis mode, not presented as an
execution failure. A descriptive survival curve is separate from predictive
calibration.

## Implementation priority and acceptance

I recommend implementing this before enabling nonbinary interventions. It would
reuse grouping, metadata and rendering work, while outcome-free loading,
full-cohort evidence, uncertainty and mode-aware execution need new contracts.
It also provides a useful independent check of denominators and censoring before
assessing a model.

Acceptance should cover a groups-only input, each of the four outcome types,
missing groups/outcomes, empty and sparse intersections, repeated patients,
weights and unequal follow-up. Verify that descriptive execution never invokes
a predictive estimator, preserves modular config fields, and produces matching
HTML/PDF evidence through the CLI and GUI. A model omitted from the config must
remain omitted from the analysis.

The implementation is tracked as a proposal in [the backlog](BACKLOG.md).
Intervention candidates and their different targets are assessed in
[the nonbinary literature review](nonbinary-posthoc-literature.md).
