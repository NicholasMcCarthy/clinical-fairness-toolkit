# Public-data CoxPH baseline reports, 30 October 2026

> Historical assessment/example. CFT 0.3.0 task defaults and implemented behavior are documented in [task-flows.md](task-flows.md) and [product_status.md](product_status.md). Statements about planned features or default matrices below describe the original assessment date.

The optional CLI survival path uses the existing standard clinical HTML renderer,
including the hybrid Consolas/blue supplied-text design and framework evidence map.
It does not apply post-hoc interventions. It is experimental research reporting,
not a released general survival-model or web-app interface.

Both source datasets are downloaded under `data/raw/survival_public/`, with source
hashes and manifests. See [dataset provenance](public-survival-datasets.md).

| Cohort | Source rows | Analysis rows | Train / validation / test | Primary horizon | Test time-dependent AUC |
|---|---:|---:|---|---|---:|
| SUPPORT2 | 9,105 | 8,967 | 5,738 / 1,435 / 1,794 | 180 days after day-three landmark | 0.577 |
| FLCHAIN | 7,874 | 7,871 | 5,036 / 1,260 / 1,575 | 1,825 days from baseline | 0.814 |

SUPPORT2 excludes 138 deaths at duration three and subtracts three days from
remaining durations. This exploratory survivor landmark matches the typical
day-three assessments; individual predictor availability has not been verified.
It changes the target population and origin, so it is not the same as prediction
from initial admission. FLCHAIN excludes its three zero-duration deaths, with no
epsilon substitution or recoding to censoring. Source files remain unchanged.

## Model and evaluation

Lifelines CoxPH, Breslow baseline hazard and default Efron handling of tied failures,
with fixed L2 penalizer 0.1. Covariates are explicitly listed in each saved config.
Preprocessing uses training-only median imputation and standardization; FLCHAIN
laboratory predictors use declared log1p transformations. Sex/race/derived age bands
are audit variables; age remains a model predictor. No counterfactual claim follows
from excluding sensitive features.

Patient rows are split 64/16/20, stratified by event status and sex, seed 20261030.
No model, horizon or threshold is selected from test results. Validation is held
aside but unused by this prespecified baseline. The fixed 0.20 horizon-risk cutoff
is illustrative. It assigns all SUPPORT2 test patients to high risk: its zero
decision-rate gaps are uninformative, not evidence of equitable clinical decisions.

Native results include all-follow-up Harrell concordance, horizon-truncated Uno
concordance, cumulative/dynamic AUC, IPCW Brier, KM calibration, KM cohort curves,
coefficients/hazard ratios and training-only proportional-hazards diagnostics.
The latter flag predictors in both datasets; these simple models need further
assessment before any clinical use. Hazard ratios describe this fitted predictive
model and are not causal effects.

Decision rates use training-reference IPCW: observed cases by the horizon get
weight 1/G(event time), patients observed beyond it get 1/G(horizon), and earlier
censoring gets no case/control contribution. Selection rates use everyone. Accuracy
and PPV use normalized weighted ratios; Brier uses the standard IPCW sum/N.
AUC/Brier are checked against scikit-survival on every run. Administrative censoring
beyond the largest evaluated horizon avoids irrelevant out-of-support late event
times; original durations remain in saved predictions and the concordance audit.

Pooled censoring assumptions may fail across covariates/groups. Small-group gaps
carry warnings; absent denominators stay undefined. AUC/Brier intervals use 200
patient bootstrap replicates conditional on the fitted model and training censoring
reference. Subgroup gaps have no uncertainty intervals. Survival decision-curve
analysis and interventions are deliberately not estimated by this baseline path.

## Reproduce

Use Python >=3.9 in an isolated environment compatible with the core dependency
bounds. Tested with Python 3.11, lifelines 0.30.0, scikit-survival 0.23.1,
scikit-learn 1.4.2, pandas 2.2.3 and NumPy 1.26.4.

```powershell
python -m pip install -e '.[survival,plots]'
python scripts/download_public_survival_datasets.py
python -m cft.cli report --config configs/report_support2_survival.yaml
python -m cft.cli report --config configs/report_flchain_survival.yaml
```

For the already prepared local environment, replace `python` with
`output/public_survival_coxph_20261030/.venv/Scripts/python.exe`.
The configs are complete, with model/data/metrics/context/attestations in one file.
They record this checkout's absolute input/output paths; edit those if moving it.

Outputs under `output/public_survival_coxph_20261030/{SUPPORT2,FLCHAIN}` include
standard `report.html`, evidence JSON, resolved config, framework map, source-row
partition membership and test survival predictions. PDFs use the same HTML and its
print stylesheet, exported offline by the existing PDF-only runtime. This does not
add an integrated CLI PDF switch or alter the web app.

The implementation accepts only fixed-cutoff CoxPH baseline runs, positive observed
durations after the declared landmark, one event type and baseline numeric features.
It does not yet support competing risks, delayed entry, time-varying covariates,
repeated-patient input, supplied survival models/predictions, regression or multiclass
report generation. Broader requirements are tracked in [BACKLOG.md](BACKLOG.md).

Metric reference: [scikit-survival evaluation guide](https://scikit-survival.readthedocs.io/en/v0.23.1/user_guide/evaluating-survival-models.html).
Model reference: [lifelines Cox regression](https://lifelines.readthedocs.io/en/latest/Survival%20Regression.html).
