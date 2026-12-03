# Clinical intervention comparisons and EquiSurv integration

The example runner selects at most ten prespecified intervention options per
task, plus baseline. Selection reflects implementation contracts and diversity
of objectives; it does not rank or choose methods using test performance.

| Task | Selected intervention options | Count |
|---|---|---|
| Binary | Group EOpp threshold; group DP threshold; minimum-sensitivity threshold; uncertainty deferral; Fairlearn DP, EOpp and EO; AIF360 equalized-odds LP, calibrated equalized odds and DP reject-option classification | 10 |
| Multiclass | Joint transition LP, FairProjection, OT-DP, LinearPost | 4 |
| Regression | Full/partial Wasserstein transport and group conformal intervals | 3 |
| Survival | Pseudo-observation multicalibration and CSD; EquiSurv when an external curve source is explicitly supplied | 2 native; optional external EquiSurv |

OT-DP and LinearPost DP share an equivalent empirical program. They are separate
reference-labelled options, not independent algorithmic evidence. Conformal
intervals/calibration aids are distinct from demographic-parity interventions.
There is no padding of smaller task sets to reach ten.

## Reproduce the reports

Use the `cft` conda environment from the repository root:

```powershell
python scripts/generate_clinical_example_reports.py --output output/clinical_intervention_reports_20261102 --comparisons --max-interventions 10
```

The current configs create 21 standard HTML reports: ten clinical task/dataset
configurations, two baseline models each plus MEPS Tweedie, seed 42. Config snapshots, exact input
configs, evidence and method states accompany them. Dataset-only configs remain
baseline-only. Ten optional comparison configs are in `configs/comparisons/`.
The [updated MEPS example](meps-expenditure-example.md) targets expected annual
expenditure and uses the same generic regression diagnostics as other datasets.
The saved per-task matrices can also be run with `python -m cft.cli benchmark
--config output/clinical_intervention_reports_20261102/configs/TASK.yaml`.

Binary fits, preprocessing and the training-only predict-sensitive-attribute probe are shared across postprocessors. Identical outcome/score calibration diagnostics are cached independently of decisions. Changed scores, outcomes or retained cohorts cannot reuse that diagnostic fit. Calibration regressions on test outcomes are evaluation diagnostics and are never applied as corrective postprocessors. Strict clinical
external adapters are separate from retained legacy research wrappers: missing
dependencies, missing group/outcome support and failures never receive baseline
metrics under an intervention name. The original binary result interface is
preserved; explicit method states accompany the evidence. AIF360 prediction
datasets contain source-model predictions, never test truth labels. Calibrated
equalized odds returns its adjusted scores for probability-based evaluation.
Decision-only methods retain base risk scores, so their AUROC need not change.

Sensitivity 0.9 and deferral coverage 0.9 are illustrative presets. AIF360
reference/comparison groups are stated in the config; they are algorithm roles,
not a finding about clinical privilege. Label 1 is the recorded endpoint/risk
flag. Reject-option classification changes decisions; it is not human deferral.
Calibrated-EO theory requires appropriately calibrated source scores; this audit
does not establish that condition. Out-of-range mixture probabilities are
incompatible rather than silently clipped. Fairness constraints may hold on
calibration data without holding exactly on the test cohort.

## Why EquiSurv needs a source-model adapter

EquiSurv requires survival curves `S(t | x, A=a)` for the **same patient** under
each alternative sensitive value. It forms a fixed reference-weighted average.
Native clinical baselines exclude the sensitive attribute from predictors, so
those alternative-input curves would be identical. That explains the original
separate numerical API. Attribute exclusion does not imply observed-group parity;
other predictors can still carry group information.

The report now accepts a non-executable NPZ curve bundle from an explicitly
attribute-aware source model. It retains both its observed-input predictions and
the EquiSurv average. The source-model row is a separate baseline; comparing
EquiSurv only against an unrelated native model would confound the model change
with averaging. Input replacement is not an identified causal intervention and
does not guarantee observed-group demographic parity.

## Export and configure EquiSurv

First generate a native baseline report to obtain `partition_membership.csv`.
Train the source model/preprocessing on exactly its training patient rows. Keep
the validation/test patients out of source-model fitting. Predict a complete
nonincreasing survival curve for each patient and alternative sensitive value.
Use the same time unit and landmark origin as the report.

```python
from cft.posthoc.equisurv_adapter import write_equisurv_curves

write_equisurv_curves(
    "external_curves.npz",
    source_rows=patient_csv_row_ids,
    training_rows=source_model_training_row_ids,
    group_values=["female", "male"],
    times=time_grid,                  # Starts at zero; covers all report horizons.
    survival=alternative_curves,      # [patients, sensitive alternatives, times]
    dataset_path="patients.csv",
    time_unit="days",
    landmark_days=0,
)
```

IDs are zero-based rows of the original input CSV, before landmark filtering.
Alternative-sensitive-value order must match the reference weights. The exporter
adds the dataset hash. The reader uses `allow_pickle=False`; no external model
code is executed by the report. It checks row uniqueness/coverage, training
partition identity, dataset hash, time units/origin, horizon support and coherent
curves starting at `S(0)=1`. Source-model training-only fitting remains an explicit
analyst attestation; a prediction file cannot prove how its model was fitted.

Add these sections to the **same complete survival config** as model, dataset
and context, then use the ordinary CLI report command:

```yaml
reporting:
  methods: [baseline, survival_equisurv]
posthoc:
  survival_equisurv:
    curves_npz: external_curves.npz
    reference_weights: [0.5, 0.5]
    source_uses_sensitive: true
    training_only_attested: true
    source_model:
      name: External CoxPH
      predictors: [age, sex]
      params: {penalizer: 0.1}
```

Prespecify the reference mix; never choose it on test outcomes. EquiSurv has no
learned validation adjustment in this adapter. The clinical web workspace also
recognizes this method when loading a config containing `curves_npz`; the file
must be accessible on the machine running the app. Native model fitting remains
audit-attribute-excluded. Curves and source-model metadata have separate hashes.

For complete real-data examples using a separately fitted age-and-sex CoxPH
source, run this after the main report suite, in the optional survival environment:

```powershell
output/public_survival_coxph_20261030/.venv/Scripts/python.exe scripts/generate_equisurv_example_reports.py --reports-root output/clinical_intervention_reports_20261102
```

This adds two companion standard reports, for SUPPORT2 and FLCHAIN, retaining
native multicalibration/CSD plus EquiSurv and the paired source-model baseline.
Uniform reference weights and source penalizer 0.1 are prespecified. These are
integration demonstrations, not test-selected optimal source models.

## Official implementation references

- [Fairlearn ThresholdOptimizer documentation](https://fairlearn.org/v0.13/user_guide/mitigation/postprocessing.html), [source](https://github.com/fairlearn/fairlearn/blob/v0.13.0/fairlearn/postprocessing/_threshold_optimizer.py): frozen scores, held-out fitting and seeded randomized decisions. Tested here with Fairlearn 0.13.0; older versions lacking a requested tolerance are explicitly incompatible.
- [AIF360 postprocessing API](https://aif360.readthedocs.io/en/stable/modules/algorithms.html#post-processing), [source](https://github.com/Trusted-AI/AIF360/tree/master/aif360/algorithms/postprocessing): EqOddsPostprocessing, CalibratedEqOddsPostprocessing and RejectOptionClassification. Tested here with AIF360 0.6.1.
- [EquiSurv paper](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2023/ads_demo/lncs14174449.pdf), [author repository](https://github.com/noorazhaoz/EquiSurv): equation-derived averaging; the inspected repository contains only its README.
- Other task-specific papers, pinned source revisions and adaptation boundaries are in [native post-processing](native-postprocessing.md).

The report output also retains `library_reference_audit.json`, containing exact installed-source digests for the four external-library classes used here.
