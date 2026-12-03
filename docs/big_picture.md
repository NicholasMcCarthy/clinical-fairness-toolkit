# What the Clinical Fairness Toolkit provides

An investigator supplies a prediction task, cohort and audit context. CFT fits a
baseline using the selected task adapter, measures predictive performance across
groups and intersections, and produces a reproducible standard evidence report.
Only supported task-specific interventions appear in the default comparison flow.

Binary decisions, multiclass decisions, numeric predictions and censored event times
require different evidence. CFT preserves those distinctions while sharing config,
provenance and reporting structure. The local CLI and clinical Streamlit workspace
serve researchers; the legacy binary research lab remains available separately.

Computed evidence, supplied declarations and unresolved human judgments remain
separate. Software tests do not establish clinical benefit, regulatory conformity,
causal fairness or prospective workflow performance. Those require appropriate
study design and accountable domain assessment. See [task flows](task-flows.md)
and [implementation status](product_status.md).
