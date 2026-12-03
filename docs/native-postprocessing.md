# Native post-processing in CFT

CFT 0.4.0 adds optional post-processing comparisons for multiclass classification,
continuous regression and right-censored survival. Baseline remains the default.
The native base model and preprocessing fit training data; learned adjustments fit validation
data; performance and subgroup comparisons use the untouched test cohort. External
EquiSurv uses a fixed configured reference mixture and a separately declared source model.
The CLI and clinical workspace use the same service and capability gate.

## Run a complete dataset example

`configs/datasets/` contains ten standalone task/dataset configurations with
source-specific intended use, population, outcome/origin, audit definitions and
methodological context. Each file contains model, data, metrics and context in
one modular object. Ethics, consent, funding and institutional declarations stay
null for the analyst to complete. Load these files in the optional collapsed
context section of the clinical workspace or use the CLI:

```powershell
python -m cft.cli report --config configs/datasets/regression_diabetes_progression.yaml
python -m cft.cli report --config configs/comparisons/regression_diabetes_progression.yaml
python -m cft.cli report --config configs/comparisons/multiclass_hcv.yaml
```

Run survival examples with the compatible optional survival environment:

```powershell
output/public_survival_coxph_20261030/.venv/Scripts/python.exe -m cft.cli report --config configs/comparisons/survival_flchain.yaml
```

The ten `configs/comparisons/` profiles enable research comparisons with
prespecified parameters. They do not select a preferred intervention using test
results. The existing task benchmark matrices retain their baseline defaults.
Rebuild the dataset examples with `python scripts/build_clinical_defaults.py`.

## Dataset configuration index

| Task | Dataset | Complete baseline config |
|---|---|---|
| binary | `diabetes_uci` | [binary_diabetes_uci.yaml](../configs/datasets/binary_diabetes_uci.yaml) |
| binary | `heart_failure_clinical` | [binary_heart_failure_clinical.yaml](../configs/datasets/binary_heart_failure_clinical.yaml) |
| binary | `meps` | [binary_meps.yaml](../configs/datasets/binary_meps.yaml) |
| binary | `support2` | [binary_support2.yaml](../configs/datasets/binary_support2.yaml) |
| multiclass | `diabetes_multiclass` | [multiclass_diabetes_multiclass.yaml](../configs/datasets/multiclass_diabetes_multiclass.yaml) |
| multiclass | `hcv` | [multiclass_hcv.yaml](../configs/datasets/multiclass_hcv.yaml) |
| regression | `diabetes_progression` | [regression_diabetes_progression.yaml](../configs/datasets/regression_diabetes_progression.yaml) |
| regression | `meps_expenditure` | [regression_meps_expenditure.yaml](../configs/datasets/regression_meps_expenditure.yaml) |
| survival | `flchain` | [survival_flchain.yaml](../configs/datasets/survival_flchain.yaml) |
| survival | `support2_survival` | [survival_support2_survival.yaml](../configs/datasets/survival_support2_survival.yaml) |

Optional comparison configs are in [configs/comparisons](../configs/comparisons/).

## Available methods and their contracts

| Canonical method | Target and implementation | Main conditions |
|---|---|---|
| `multiclass_lp` | Group-specific stochastic class transitions; empirical DP, EOpp or full conditional-confusion EO constraints | True calibration classes and groups; each required class/group denominator must exist; seeded joint randomized decisions |
| `multiclass_fairprojection` | KL information projection of complete class-score vectors | Attribute-aware DP; score-proxy EO requires explicit conditional-calibration acknowledgement; retain stochastic decision semantics |
| `multiclass_ot_dp` | Empirical Bayes-cost classification LP under DP | Shares the equivalent DP program with LinearPost; these are not independent algorithmic evidence |
| `multiclass_linearpost` | Attribute-aware linear fair-risk adjustment, using a primal LP and its dual decision rule | Seeded cost perturbation; DP or explicitly acknowledged conditional-score EO; attribute-blind auxiliary estimation is not implemented |
| `regression_wasserstein` | Weighted one-dimensional empirical quantile mapping to a common barycenter | Group available for application; unseen calibration groups are incompatible; deterministic mid-ranks for ties |
| `regression_partial_transport` | Partial quantile repair | `alpha=0` gives full repair, `alpha=1` unchanged; interpolation retains `sqrt(alpha)` of the original score |
| `regression_group_conformal` | Symmetric Mondrian split-conformal intervals around the frozen predictor | Held-out residuals and exchangeability within group; optional cluster-maximum calibration; arbitrary survey weights are rejected |
| `survival_multicalibration` | Jackknife-KM pseudo-risk observations and bounded residual boosting | Finite primary-group/original-score-bin auditor class; independent censoring within declared strata and horizon support |
| `survival_csd` | KM sampling and quantile-residual survival-distribution calibration | Full curves and duration/event calibration records; explicit opt-in for linear tails; calibration aid without a group-parity guarantee |
| `survival_equisurv` | External curve-bundle adapter and averaging API | Requires an attribute-aware external source, matched training/test row identity and a prespecified reference mix; paired source-model baseline retained |

No independent binary threshold is fitted to each class. Classification outputs
remain one joint class decision. Transition and projection vectors represent a
decision policy, not calibrated disease risks. Reports distinguish expected
policy metrics from realized decisions, with the seed recorded. EO proxy
constraints use base probabilities as conditional outcome estimates; set
`assume_conditional_calibration: true` only when that assumption is justified.
The default examples use DP for score-based multiclass methods.

Regression distributional DP equalizes predictions, not clinical need, MAE or
calibration. The comparison table separately measures error, signed-bias gaps
and an empirical prediction-distribution W₂ gap. Partial repair uses the
paper's squared-Wasserstein fairness convention. Finite tied samples use a
deterministic mid-rank approximation, without claiming the jitter-based
distribution-free theorem for those ties. Scores beyond the calibration support
map to endpoint quantiles; this can materially change tail predictions.

Conformal intervals preserve point predictions. Compare achieved coverage and
width together. A calibration rank beyond the available sample gives an
unbounded interval rather than a falsely finite guarantee. Cluster calibration
uses the maximum residual per cluster/group, changing the coverage unit to a
new group-containing cluster. MEPS person weights do not establish the
exchangeability or likelihood-ratio contract required for weighted conformal
inference; those comparisons receive an explicit incompatible status.

Survival methods preserve observed duration/event coding. Pseudo-observations
may lie outside [0,1] and are not clipped; predictions are bounded. The finite
auditor class is narrower than Ye and Li's full universal-adaptability method.
Across-horizon isotonic repair preserves valid curves but can alter calibration;
fitting diagnostics record residual error after repair. Independent censoring
within configured strata remains an assumption.

CSD uses a frozen model's full curves, held-out calibration outcomes and a
training-reference KM distribution for censored-time simulation. Simulations
are calibration approximations, not newly observed events. Linear tails require
`allow_linear_tail: true`; otherwise unidentified quantiles are incompatible.
The CFT adapter uses original-patient counts in the finite-sample rank correction
and records Monte Carlo draws and quantile crossings. Its quantile rearrangement
does not carry an unconditional concordance-preservation claim. This is not an
exact reproduction of the source paper's experimental pipeline.

EquiSurv's equation is implemented for explicit arrays of source-model curves
under alternative sensitive values. It is derived from the paper: the inspected
repository contains only a README at its recorded revision. Using the primitive
uses the external NPZ curve adapter. The native gate requires that explicit
source rather than labelling an unchanged audit-excluded prediction as a mitigation.
See the [complete EquiSurv integration guide](clinical-intervention-comparisons.md).

## Configuration and evidence

```yaml
reporting:
  methods: [baseline, regression_wasserstein, regression_partial_transport]
posthoc:
  regression_partial_transport:
    alpha: 0.5
```

Parameters live in the same configuration as the model and attestations.
`task_analysis.interventions` records each method's objective, fitting partition,
calibration count, parameters, status, metrics, subgroup results and reference.
Executed, incompatible and failed methods are distinct. A missing optional
survival backend is recorded separately by the task planner. No incompatible
method receives baseline scores under its own name. Numeric failures are
retained in reports and make task benchmark runs fail.

Standard output includes `posthoc_results.json`, `posthoc_results.csv`, per-method
test predictions and a fitted local pipeline artifact. Policy probabilities are
named separately from disease probabilities. Baseline overall/subgroup sections
remain baseline results; the mitigation section contains the comparisons.
Green/red cells show directional extrema, not statistical significance.
Interval width and coverage are not ranked independently.

Regression subgroup figures show MAE/RMSE magnitudes and signed mean residual
around zero, in outcome units. They use already weighted subgroup estimates
where weights are supplied. These are point plots without invented confidence
intervals, including secondary and intersectional breakdowns.

## Papers and reference code

Exact repository revisions, inspected paths, licence observations and adaptation
scope are packaged in [references.json](../src/cft/posthoc/references.json).
Implementations in `src/cft/posthoc/` are independently written NumPy/SciPy
algorithms; reference environments were not installed and no deep-learning code
is imported or vendored.

| Method family | Primary paper | Reference implementation inspected |
|---|---|---|
| Multiclass transitions | [Putzel and Lee](https://arxiv.org/abs/2201.04461) | [scotthlee/fairness, aaai](https://github.com/scotthlee/fairness/tree/aaai), `balancers.py`, Apache-2.0 |
| FairProjection | [Alghamdi et al.](https://proceedings.neurips.cc/paper_files/paper/2022/file/fd5013ea0c3f96931dec77174eaf9d80-Paper-Conference.pdf) | [HsiangHsu/Fair-Projection](https://github.com/HsiangHsu/Fair-Projection), multi-group/multi-class `GroupFair.py` and `coreMP.py`, MIT |
| Classification OT and LinearPost | [Xian et al.](https://proceedings.mlr.press/v202/xian23b.html), [Xian and Zhao](https://arxiv.org/abs/2405.04025) | [uiuctml/fair-classification](https://github.com/uiuctml/fair-classification), `postprocess.py`, MIT; shared DP program |
| Regression transport | [Chzhen et al.](https://arxiv.org/abs/2006.07286), [Chzhen and Schreuder](https://doi.org/10.1214/22-AOS2198) | [rxian/fair-regression](https://github.com/rxian/fair-regression), related 2024 transport code, MIT; no privacy mechanism ported |
| Group intervals | [Romano et al.](https://hdsr.mitpress.mit.edu/pub/qedrwcz3/release/8) | [yromano/cqr](https://github.com/yromano/cqr), calibration/rank examples; own symmetric residual implementation |
| Survival multicalibration | [Ye and Li](https://arxiv.org/html/2405.15948v4) | Paper-derived restricted auditor; no official code identified |
| CSD | [Qi et al.](https://proceedings.mlr.press/v235/qi24a.html) | [MakeSurvivalCalibratedAgain](https://github.com/shi-ang/MakeSurvivalCalibratedAgain), `icp/`, MIT; successor to the legacy CSD repository |
| EquiSurv | [Zhao and Ng](https://ecmlpkdd-storage.s3.eu-central-1.amazonaws.com/preprints/2023/ads_demo/lncs14174449.pdf) | [EquiSurv](https://github.com/noorazhaoz/EquiSurv), README only, no declared code licence; independent equation implementation |

## Verification

```powershell
python -m pytest tests/test_native_posthoc.py tests/test_task_flows.py
output/public_survival_coxph_20261030/.venv/Scripts/python.exe -m pytest tests/test_native_posthoc.py tests/test_survival_reporting.py
```

Tests include analytical KL projection, empirical LP constraints, joint seeded
decisions, repair endpoints, conformal ranks/cluster units, uncensored KM
jackknife identities, censoring support, survival-curve coherence, test-label
independence and actual standard-report integration. These establish software
contracts, not clinical validation or the full population guarantees of every
referenced method.


## Generated examples, 2 November 2026

The refreshed baseline HTMLs are indexed in
[baseline reports](../output/new_task_baselines_20261102/index.html).
Separate [comparison reports](../output/nonbinary_interventions_20261102/index.html)
cover the same six datasets and two baseline models per dataset. These are actual
standard reports, with resolved configs, method evidence and predictions beside
them. Across the 12 comparison runs, 26 adjustments executed and ten were
incompatible: the diabetes test cohort includes an Unknown/Invalid group absent
from calibration (eight method/model combinations), and MEPS survey weights
preclude the present group-conformal contract (two combinations). No patients
were dropped or seeds changed to make those comparisons appear applicable.
