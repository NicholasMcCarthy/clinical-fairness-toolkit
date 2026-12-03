# Downloaded public survival datasets

> Implementation update, 1 November 2026: see [task-flows.md](task-flows.md) for the four native task flows and capability gate. Source-specific provenance and literature assessments below retain their original dates; nonbinary fairness interventions remain disabled.

Downloaded and validated 30 October 2026 using
`scripts/download_public_survival_datasets.py`. Full source files, parsed CSVs,
SHA256 hashes, retrieval metadata and aggregate assessments are retained under
ignored `data/raw/survival_public/`; patient rows are not added to Git.
No survival library installation, imputation, model fitting or dataset split
was needed to download and inspect them.

## Files and verified contents

| Dataset | Local CSV | Rows | Events | Right-censored | Overall censored |
|---|---|---:|---:|---:|---:|
| SUPPORT2 | `data/raw/survival_public/support2/support2.csv` | 9,105 | 6,201 | 2,904 | 31.89% |
| FLCHAIN | `data/raw/survival_public/flchain/flchain.csv` | 7,874 | 2,169 | 5,705 | 72.45% |

These counts are computed from the downloaded sources. SUPPORT2 has 47 CSV
columns, including `d.time` and `death`. The existing classification cache at
`data/raw/support2/support2.csv` has no `d.time`; it was preserved unchanged.
Do not try to construct survival targets from that reduced cache or join the
two files by row position without a verified identity/alignment contract.

FLCHAIN has 11 columns including `futime` and nominal `death={alive,dead}`.
The CSV preserves those labels; summaries explicitly map `dead` to observed
event and `alive` to right censoring, consistent with the upstream loader.
ARFF category bytes were decoded and '?' became missing CSV cells; the raw
ARFF remains intact. No patient was removed and no missing value was imputed.

| Dataset | Duration | Observed-event code | Audit attributes |
|---|---|---|---|
| SUPPORT2 | `d.time`, days | `death=1`; `death=0` means censored | sex, race, age, education, income |
| FLCHAIN | `futime`, days | `death=dead`; `alive` means censored | sex, age |

Source documentation: [SUPPORT description](https://hbiostat.org/data/repo/supportdesc),
[Vanderbilt download/permission page](https://hbiostat.org/data/),
[FLCHAIN documentation](https://scikit-survival.readthedocs.io/en/stable/api/generated/sksurv.datasets.load_flchain.html),
and the [upstream event-coding implementation](https://github.com/sebp/scikit-survival/blob/v0.28.0/sksurv/datasets/base.py).

## Group and horizon support

SUPPORT2 contains 3,980 females and 5,125 males. Race categories are white
(7,191), black (1,391), hispanic (290), other (112), asian (79), and missing
(42). Race is not complete and missing values must not silently become an
observed ethnicity. Intersections may be considerably smaller than marginals.

FLCHAIN contains 4,350 females and 3,524 males. It has no race field in this
source, so a race audit must not be fabricated from other attributes.

The following counts use cumulative cases (event observed by the horizon),
observations beyond the horizon, and censoring on/before the horizon. This
last category follows an explicit strict-beyond tie convention. Counts are
descriptive support diagnostics, not IPCW-weighted outcome estimates.

| Dataset | Horizon, days | Events by horizon | Observed beyond horizon | Censored on/before horizon |
|---|---:|---:|---:|---:|
| SUPPORT2 | 60 | 3,159 | 5,946 | 0 |
| SUPPORT2 | 180 | 4,265 | 4,840 | 0 |
| SUPPORT2 | 365 | 5,043 | 3,994 | 68 |
| FLCHAIN | 365 | 267 | 7,549 | 58 |
| FLCHAIN | 1,095 | 606 | 7,137 | 131 |
| FLCHAIN | 1,825 | 935 | 6,744 | 195 |

SUPPORT2's fully observed 180-day horizon is useful for an eventual
classification-versus-survival consistency experiment on the same patients,
once prediction origin is aligned. FLCHAIN tests longer follow-up and heavier
overall censoring. Its overall 72.45% censoring does not mean 72.45% of
five-year labels are unknown: horizon-specific support must be reported.

## Suitability and preparation still required

- SUPPORT assessments are mostly from study day three, according to the
  source documentation. Define a valid prediction origin/risk set and duration
  alignment before using day-three predictors. Do not describe them as
  automatically available at initial admission.
- Exclude outcome/future variables from predictors. SUPPORT examples include
  costs, length of stay, later disability, DNR timing and prior model/prognosis
  estimates when not part of the intended prediction protocol. `death`,
  `hospdead` and `d.time` are outcomes/timing, not general covariates.
- FLCHAIN `chapter` describes cause of death and has 5,705 missing values,
  matching the number censored. Exclude it from prospective prediction and
  from automatic feature selection. `creatinine` has 1,350 missing values.
- SUPPORT has substantial predictor missingness: for example urine 4,862,
  glucose 4,500 and BUN 4,352. Fit imputation/preprocessing on training data
  only; assess missingness by audit group.
- SUPPORT has no zero-duration records. FLCHAIN has three, all observed deaths;
  they must not be discarded as censored/no-follow-up observations. Retain the
  source rows and define a backend-specific time-resolution/index policy
  before fitting; do not add an arbitrary epsilon silently. SUPPORT's minimum
  recorded duration is three days, including 138 deaths, which also matters
  when defining a day-three landmark.
- No age-band definition has been imposed. Age audit bands are optional,
  dataset-appropriate configuration, not a mandatory universal grouping.
  FLCHAIN's ages range from 50 to 101. Check that the selected bands have
  enough observations to support comparisons.
- Neither download is a clinical validation of a fairness intervention.
  Choose splits, time horizons, censoring models and uncertainty procedures
  before inspecting method performance.

## Provenance and reproducibility

SUPPORT2 archive: `https://hbiostat.org/data/repo/support2csv.zip`.
Vanderbilt grants use with attribution to the source and original paper; raw
data are kept local rather than asserting new redistribution rights.
FLCHAIN ARFF is pinned to scikit-survival tag `v0.22.2` at
`https://raw.githubusercontent.com/sebp/scikit-survival/v0.22.2/sksurv/datasets/data/flchain.arff`.
The data came from a versioned distribution; that is not a claim that a code
licence alone settles dataset redistribution rights.

| File | SHA256 |
|---|---|
| SUPPORT2 raw ZIP | `8ed43980742a18e1847a8dfc5530bc4b30564ad9e4ad1b1b50bbc5d29d8c86fe` |
| SUPPORT2 CSV | `79621945edf2a5c8dc36359684ff356d3c6025e773ba4fefac26f865f7894c78` |
| FLCHAIN raw ARFF | `bf2600ec437dd19071f73bdad82de681780457d1141ec36ed551b0026e6e5773` |
| FLCHAIN parsed CSV | `e20e77ce5cbd8bac9c5e25894dec667d988d92f08451e81466f2936f171d5379` |

Run from the repository root using the existing cft environment:

```powershell
python scripts/download_public_survival_datasets.py
```

Existing raw downloads are hash-checked and reused by default. `--refresh`
requests a fresh source copy. The script records response ETag/Last-Modified
where supplied, download time, source/citation URLs, row/target checks,
missingness and group/horizon counts in the local JSON manifests. The current
classification loaders and caches are unchanged.
