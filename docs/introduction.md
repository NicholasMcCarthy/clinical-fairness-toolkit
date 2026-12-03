# Clinical fairness audits across prediction tasks

CFT supports local retrospective audits of binary classifiers, multiclass
classifiers, continuous regressors and right-censored survival models. Its main
output is a standard clinical evidence report that combines task-specific computed
results with optional intended-use context and human-supplied attestations.

The clinical question determines the target, prediction origin, affected groups,
meaningful errors and decision consequences. A single aggregate gap cannot establish
clinical fairness. Baseline evaluation is useful even when a fairness intervention
is unavailable or inappropriate. Interventions require a validated implementation
for the selected task; binary methods are not silently transferred to other targets.

The primary datasets are clinical or healthcare-related. General fairness benchmarks
remain available as research inputs. See [task flows](task-flows.md),
[the user guide](user_guide.md) and [current limitations](product_status.md).
