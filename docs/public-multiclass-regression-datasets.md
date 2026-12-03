# Public multiclass and regression fairness dataset shortlist

> Implementation update, 1 November 2026: see [task-flows.md](task-flows.md) for the four native task flows and capability gate. Source-specific provenance and literature assessments below retain their original dates; nonbinary fairness interventions remain disabled.

Assessed 30 October 2026. These are public datasets with recorded demographic
attributes suitable for subgroup and intersectional audits. Some are established
fairness benchmark families; others are practical fairness-audit candidates, not
datasets originally designed to certify fairness. This is a source review, not a
new download, modelling run, or claim that the toolkit currently supports these
nonbinary targets.

Healthcare-first revision: retain diabetes readmission and MEPS, replace student
outcomes with HCV diagnostic categories, and replace ACS income with diabetes
progression for the primary demo suite. The nonclinical examples below remain
secondary options. These recommendations do not trigger downloads or model runs.

## Multiclass classification

### Diabetes 130-US Hospitals: retain all three readmission categories

- Source: [UCI dataset 296](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008).
- Scale: 101,766 hospital encounters, not 101,766 distinct patients.
- Target: original `readmitted` values `<30`, `>30`, `NO`.
- Audit attributes: recorded `gender`, `race`, and ten-year `age` intervals.
- Clinical relevance: compares prediction quality for early readmission, later
  recorded readmission and no recorded readmission, rather than combining the
  last two categories into a single negative class.

Implementation assessment: a strong first clinical multiclass example. The current
`src/cft/datasets/diabetes.py` loader intentionally binarizes `<30` versus the rest;
the new adapter must preserve original labels and leave the binary adapter intact.
Keep all encounters of a patient in one partition using `patient_nbr`, and exclude
identifiers from predictors. Define admission-versus-discharge prediction time,
then restrict predictor availability accordingly. Document handling of deaths,
hospice dispositions, missing race and unknown/invalid gender. `NO` means no
recorded readmission; it is not evidence of lifelong freedom from readmission.
The three categories do not supply full event-time/censoring data for a survival
analysis. Sources: [UCI metadata](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
and the current local adapter.

### HCV diagnostic categories: healthcare alternative to student outcomes

[UCI HCV data, dataset 571](https://archive.ics.uci.edu/dataset/571/hcv+data)
contains 615 records, laboratory measurements, `Age` and recorded `Sex` (`f`/`m`).
Retain the five `Category` labels: blood donor, suspect blood donor, hepatitis,
fibrosis and cirrhosis. These are diagnostic categories, not five interchangeable
severity grades or future event probabilities.

Assessment: a compact clinical multiclass demo. Inspect class-by-sex/age counts;
rare categories can make sensitivity and intersectional gaps unestimable. Preserve
the suspect-donor label unless a separate, justified target is declared. Drop the
identifier, fit missing-value handling on training data, and document diagnostic
label construction and predictor availability. This is a candidate fairness audit,
not an established large demographic fairness benchmark.

### Predict Students' Dropout and Academic Success (secondary nonclinical option)

- Source: [UCI dataset 697](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success).
- Scale: 4,424 student records from a Portuguese higher-education institution.
- Target: `Dropout`, `Enrolled`, `Graduate` at normal course completion time.
- Audit attributes: `Gender`, age at enrollment and nationality; other
  socioeconomic attributes can support additional context-specific audits.
- The authors code Gender as 1 male / 0 female. This is the dataset's recorded
  variable and should not be presented as a comprehensive gender taxonomy.
  See [the original dataset paper, Appendix A](https://www.mdpi.com/2306-5729/7/11/146).

Implementation assessment: a smaller, readily interpretable three-class example
with imbalanced outcomes. Enrollment-time prediction must exclude first- and
second-semester performance fields; later prediction landmarks can include only
the semesters already completed. `Enrolled` is a distinct recorded status, not an
observed eventual dropout or graduation. Check class-by-group counts before
interpreting intersectional differences. Source: [UCI study and feature description](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success).

## Regression

### MEPS healthcare expenditure: continuous dollar outcome

- Source: [AHRQ MEPS 2023 Full-Year Consolidated, HC-251](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251).
- Scale: 18,919 records in the published expenditure codebook, before analytical
  eligibility and positive-survey-weight filtering.
- Target: `TOTEXP23`, total annual healthcare expenditure in dollars; retain it
  numerically rather than creating a high/low expenditure class.
- Audit attributes: `SEX`, `RACETHX` or `RACEV1X`, and `AGE23X`.
  [Target codebook](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_codebook.jsp?PUFId=H251&prfricon=yes&varName=TOTEXP23),
  [full variable and survey documentation](https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h251/h251doc.shtml).

Implementation assessment: the strongest clinical regression candidate here, with
zeros and a heavy right tail to exercise group MAE/RMSE, underprediction and
calibration. An optional log transform must not replace dollar-scale evaluation.
Retain the survey design and use appropriate survey-weighted analysis for
population claims (`PERWT23F` for ordinary person-level variables; the documentation
specifies different weights for some questionnaire subsets). Group household
members for splitting and account for the survey design in uncertainty, rather
than assuming all records are independent. Define predictor timing and exclude
same-year expenditure components or other variables unavailable at prediction
time. Source: [AHRQ HC-251 documentation](https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h251/h251doc.shtml).

MEPS is already represented in AIF360's fairness datasets, but its supplied loader
uses a different, binary utilization target. It does not directly provide this
expenditure regression task. [AIF360 MEPSDataset20 documentation](https://aif360.readthedocs.io/en/stable/modules/generated/aif360.datasets.MEPSDataset20.html).
Expenditure is also a proxy for care received, not a direct measure of clinical
need; accurate prediction of spending does not establish fair allocation of care.
This target-choice issue is discussed in
[Obermeyer et al., Science 2019](https://doi.org/10.1126/science.aax2342).

### Diabetes progression: healthcare alternative to ACS income

The [scikit-learn diabetes regression dataset](https://scikit-learn.org/stable/datasets/toy_dataset.html#diabetes-dataset)
has 442 patients, ten baseline predictors including age and recorded sex, and a
numeric measure of progression one year later. It is a different dataset from the
101,766-encounter hospital readmission dataset.

Assessment: a convenient small clinical regression demo. Preserve the quantitative
target rather than thresholding it. Use
[`load_diabetes(as_frame=True, scaled=False)`](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html)
to retain raw audit variables, then fit model preprocessing on training data only.
Verify sex-code labels before giving groups demographic names; do not infer them
from sign after scaling. The original target is documented only as a progression
measure, so do not invent clinical units or action thresholds. With 442 patients,
intersectional estimates need uncertainty and small-group warnings. Sources:
[original data description](https://www4.stat.ncsu.edu/~boos/var.select/diabetes.html)
and the linked scikit-learn documentation.

### Parkinson's Telemonitoring (optional repeated-measures regression test)

[UCI dataset 189](https://archive.ics.uci.edu/dataset/189/parkinsons+telemonitoring)
provides 5,875 voice-measurement rows from only 42 people. The numeric targets are
motor or total UPDRS, with age and recorded sex available. UCI describes the
targets as linearly interpolated clinician scores.

Assessment: useful for testing patient-grouped splitting and clustered uncertainty,
but not a primary demographic fairness benchmark. Split by `subject#`; do not count
recordings as independent patients. Exclude the other UPDRS target from predictors
when evaluating a voice-based model. Treat contemporaneous severity estimation and
future progression forecasting as separate tasks with separate timing rules.

### ACS personal-income regression using Folktables source data (secondary nonclinical option)

- Source: [Folktables ACS data and task definitions](https://github.com/socialfoundations/folktables).
- Suggested initial slice: 2018 California one-year person records, with the
  eligibility filter explicitly fixed. Size depends on state/year/filter choices.
- Target: numeric `PINCP`, personal income; remove the standard `>50000` label
  transformation. This is a custom regression task on the source data, not the
  predefined binary `ACSIncome` task.
- Audit attributes: `SEX`, `RAC1P`, age (`AGEP`), with `HISP` available in raw ACS
  for a separately defined ethnicity audit.

Implementation assessment: a useful general regression benchmark with many groups
and configurable state/year distribution shifts. The existing binary processed
cache is insufficient; preserve raw income. Fix the outcome units, eligibility,
adjustment-factor handling, treatment of zero/negative values, and any log transform.
Do not use component income variables to trivially reconstruct the outcome.
Consider household grouping, person weights (`PWGTP`) and survey-aware uncertainty
for population estimates. Pin a source release and record all filters. Sources:
[Folktables target construction](https://github.com/socialfoundations/folktables),
[Census PUMS variable definitions](https://api.census.gov/data/2022/acs/acs1/pums/variables.html).

## Suggested order

For the clinical toolkit, use original three-class diabetes readmission plus HCV
categories for multiclass, and MEPS expenditure plus diabetes progression for
regression. Parkinson's is an optional repeated-measures software test. Use student
outcomes and ACS income as secondary domain checks.
The recommendation is based on target suitability and audit attributes, not an
assertion that every target or demographic label is unbiased.

These require the proposed task adapters (V020-15/16/18). Report per-class rates
and class/group support for multiclass tasks; report outcome-scale errors and
residual bias for regression. Existing binary threshold interventions must not be
silently enabled. Keep all context, target definitions, exclusions and weights in
the same modular config as model specifications.
