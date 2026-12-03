# Synthetic clinical teaching scenarios

These are toy binary classification examples, not simulations of a particular
assay, disease, clinical pathway, or patient population. `A` is a synthetic
binary group used to illustrate fairness comparisons. The predictors are
generic measurements (`x0`, `x1`, `x2`); no patient records are used.

| Scenario | Illustrative decision | Primary metric | Companion check |
| --- | --- | --- | --- |
| `clinical_rule_in` | Confirm disease before consequential treatment | PPV (`precision`) | Sensitivity at least 0.50 |
| `clinical_rule_out` | Exclude disease before discharge or ending workup | NPV (`npv`) | Sensitivity at least 0.90 |
| `clinical_screening` | Refer possible cases for further testing | Sensitivity (`recall`) | Specificity at least 0.50 |
| `clinical_confirmatory` | Avoid an unnecessary invasive second-stage workup | Specificity | Sensitivity at least 0.50 |
| `clinical_triage` | Flag deterioration for escalation | Balanced accuracy | Inspect both sensitivity and specificity |

The `auto` threshold strategy chooses the scenario's primary metric using
**validation data only**. It considers every distinct validation score and
requires each decision arm to contain at least 5% of patients. The companion
floor prevents a one-sided threshold from winning. If no threshold meets the
constraints, the run fails rather than silently reporting a misleading optimum.
An explicit `threshold.strategy` such as `youden` or `fixed` overrides this
teaching default. Test data is reserved for evaluation.

PPV and NPV change with disease prevalence. A high NPV in a low-prevalence
cohort can coexist with unacceptable missed cases; a high PPV can coexist with
poor case detection. For a real decision, specify the acceptable miss and
false-alarm rates, workflow capacity, target population, and harms before
selecting a threshold. The floors above are pedagogic placeholders.
For background, see the [CDC definitions of sensitivity and specificity](https://www.cdc.gov/labtraining/docs/job_aids/additional_resources/sensitivity_and_specificity_final_5_23_2022_508.pdf)
and the [BMJ note on prevalence and predictive values](https://www.bmj.com/content/309/6947/102.1).

Run all five small examples:

```bash
python -m cft.cli benchmark --config configs/benchmarks/clinical_synthetic.yaml
```

For one example, set `dataset.scenario: clinical_rule_in` in
`configs/synthetic.yaml`, leave `threshold.strategy: auto`, then run:

```bash
python -m cft.cli run --config configs/synthetic.yaml --method baseline
```
