# Release-candidate acceptance

The acceptance runner exercises an **installed wheel**, outside the checkout.
It uses deterministic synthetic data, not public-data downloads or patient data.
Each task covers baseline training, saved models, prediction tables, dataset-only
audits and outcome-free partial reports. App outputs and the actual downloaded
config are compared with CLI results, including reuse from a different directory.
The optional PDF run exports the matching standard report in both interfaces.

```powershell
python -m build
python -m venv output/clean-release
output/clean-release/Scripts/python.exe -m pip install "dist/clinical_fairness_toolkit-0.4.0-py3-none-any.whl[plots,demo,survival,pdf]"
output/clean-release/Scripts/python.exe -m pip check
# Run from an unrelated directory, using absolute paths:
python -I /path/to/scripts/release_acceptance.py --output /path/to/acceptance --app --pdf
```

Use the clean environment's Python for the final command. `--tasks binary
multiclass regression` runs the core-only selection. PDF export also needs
platform graphics/font libraries; see README. The runner writes per-case logs,
configs, evidence and `acceptance.json`; any failed case returns a nonzero exit.
The source checkout need not be importable. `-I` and separate CLI processes
prevent accidental use of the editable checkout.

GitHub Actions now installs wheels into environments **without inherited site
packages**, runs `pip check`, and runs this matrix on Windows/Linux and supported
Python versions. The optional survival/PDF job covers all four tasks and retains
its acceptance summary as an artifact. See the
[current hosted results](https://github.com/NicholasMcCarthy/clinical-fairness-toolkit/actions/workflows/ci.yml).
Local success must not be represented as hosted success.

## Findings fixed during this acceptance pass

- New Streamlit releases resolve AppTest paths relative to the test source: use
  absolute app paths. Optional AIF360 tests must not assume an installed extra.
- Committed HTML hashes need exact byte preservation on every checkout platform.
  Git attributes now preserve report/PDF artifact bytes.
- WeasyPrint's newer resource-fetching API needs an adapter. Both old/new paths
  retain embedded-only resource fetching; network/file resources remain blocked.
- The app must restore event fields, grouped identifiers and all configured
  horizons. Replace must not inherit demo model parameters; merge must preserve
  the active model/dataset. Explicit context clears must clear the widgets too.
- App-uploaded CSV bindings must remain valid when the saved config is used from
  a different directory. They now use explicit absolute local cache paths.
- Native binary custom-data loading must honour an explicit predictor list.
  Unlisted columns are excluded while audit metadata/group identifiers retain
  their existing split contract. Predictor specifications through `features` are
  resolved consistently with `dataset`.
- Missing optional dataset dependencies receive a missing-dependency state.
  A completed example suite requires executed baselines, not substituted results.
- Native binary result names `auprc` and `ece_10` retain their interface and must
  not create additional false-unavailable rows for their standard metric names.

## Clinical example reproduction

The separate [clinical example script](../examples/reports/README.md) remains the
fresh reproduction path for the complete health/clinical suite. Its documented
extras include AIF360 (also used by the MEPS loader), Fairlearn and ucimlrepo.
Missing libraries/data remain explicit. The dataset loaders may download public
sources on demand, so a fresh clinical run needs network/data access.

The committed clinical reports retain their historical calculations. Acceptance
runs write ignored output folders and do not overwrite them or relabel prior
results as new experiments. This release verification does not implement the
remaining uncertainty/calibration/censoring enhancements in the
[report gap review](report-gap-review-20261103.md), publish to PyPI or change
repository visibility.
