# CFT analysis methodology

CFT 0.4.0 separates baseline evidence from intervention availability and runs one
prediction task per suite. The authoritative task/model/capability surface is
`src/cft/tasks.py`; the complete legacy research method catalog remains in
`src/cft/methods/catalog.py`.

## Analysis sequence

1. Resolve one config containing task, data roles, model, evaluation and context.
2. Validate target/model/method compatibility before fitting.
3. Establish independent or grouped training/validation/test partitions.
4. Fit imputation, encoding, scaling and baseline model on training only.
5. Fit any requested thresholds/postprocessors on validation only when applicable.
6. Evaluate untouched test data with task-specific subgroup and intersectional metrics.
7. Save standard report, evidence, resolved config and task run status.

[Task flows](task-flows.md) specify models, estimands, output semantics and known
limits. Native nonbinary baseline policies do not fit fairness interventions or tune
models on test. They remain useful evidence reports without a mitigation section.
Optional [native postprocessors](native-postprocessing.md) have task-specific
contracts and are compared separately against that frozen baseline.

## Fairness quantities

A max–min group gap is a descriptive contrast, not a causal effect or hypothesis
test. Report the underlying rates/errors and their denominators. Binary and per-class
sensitivity require observed positives; PPV requires predicted positives. Undefined
quantities remain unavailable. Regression uses group MAE/RMSE and signed residual
comparisons. Survival requires declared horizons and a censoring assumption for
outcome-dependent rates. Demographic parity of selections does not establish equal
error quality or clinical benefit.

For deferral, retained-set performance must be paired with overall/group coverage.
The result does not include the unobserved outcome of a clinician or alternative
pathway for deferred patients. Attribute replacement measures model sensitivity;
it is not automatically an identified causal counterfactual.

## Scope of validation

The curated postprocessors are software-tested task implementations. This
does not establish clinical acceptability, external validity or suitability for a
particular demographic policy. Native method contracts distinguish empirical
constraints, calibration aids and guarantees that require additional assumptions.
Optional library absence and execution failure are explicit states. The larger
research catalog retains experimental/deprecated methods outside the default suite.

## References and historical research

[Related work](related_work.md) links primary sources. The preserved broad matrices
are `configs/benchmarks/research/*_legacy.yaml`; historical analyses retain their
original populations, methods and counts. They are not relabelled as new clinical
suite results. Test code and actual run manifests, rather than a static method/run
count in an old manuscript, determine current software behavior.
