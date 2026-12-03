# Clinical report fixtures

> Historical assessment/example. CFT 0.3.0 task defaults and implemented behavior are documented in [task-flows.md](task-flows.md) and [product_status.md](product_status.md). Statements about planned features or default matrices below describe the original assessment date.

Generate from the repository root in the `cft` environment:

```powershell
conda run -n cft python scripts/generate_sample_clinical_reports.py
```

The generator requires the existing core/plots dependencies plus `reportlab`.
PDFs embed installed Consolas regular/bold fonts (default: `C:/Windows/Fonts`).
On another system set `CFT_REPORT_FONT_DIR` to a directory with legally installed
`consola.ttf` and `consolab.ttf`; system font files are not bundled in the repo.
It creates two independent samples under `output/pdf/clinical_samples/`:

- `heart_failure_baseline/report.pdf`: uncalibrated logistic regression, no post-hoc strategies.
- `diabetes_posthoc/report.pdf`: uncalibrated logistic regression baseline and five independently applied strategies (sensitivity floor, equal opportunity, group recalibration, cost-sensitive threshold, uncertainty deferral).

Each folder includes the resolved sample YAML, machine-readable evidence, legacy
HTML companion, TRIPOD evidence map, calibration image, input hashes, a sample
manifest and cached per-method metrics/predictions. The new monospace PDF layout
is a reproducible design fixture; it does not replace the existing HTML/demo
renderers. All results come from actual toolkit runs, not fabricated metrics.

Use `--sample heart_failure_baseline` or `--sample diabetes_posthoc` for one
fixture. Use `--refresh` to rerun model fitting. Without it, matching cached runs
are reused so report layout can be refined quickly. Rebuilding the processed
dataset cache is a separate, explicit operation. Exact reproduction requires
the same input hashes and software environment; timestamps/run IDs vary.

Optional content regression checks (requires `pypdf` and `pdfplumber` in the QA environment):

```powershell
python scripts/validate_sample_clinical_reports.py
```

Render every PDF page with Poppler for visual regression review. Check repeated
headers/footers, table wrapping, page breaks, change colours and calibration
plots; text extraction alone cannot verify appearance.

These are retrospective software examples, not clinical validations. The heart
failure fixture prominently discloses that the current loader retains follow-up
duration. Both retain original processed cache splits and avoid claiming newly
verified split provenance. Missingness/source governance and patient-clustered
uncertainty need further review. No test-based 'best method' recommendation is
made; method objectives and costs are illustrative and prespecified.

## Text provenance and user input

Medium blue (`#2463A6`) denotes supplied narrative/configuration values: title,
population, source URL, intended use/users, setting, horizon, decision consequences,
governance statements and explicit model/method parameter values. In these fixtures
the sample generator supplies those entries; blue does not mean the human user
personally wrote or verified them. Template prose, labels, warnings and computed
results remain black. Red/green metric changes retain their separate meaning.

Users do not write performance summaries, subgroup tables, calibration commentary,
statistics, metric definitions or software provenance. A basic audit requires data
or predictions, outcome/positive-class mapping, grouping attributes and an evaluation
split/model route. Context for a detailed report is typically 6-8 short entries:
title, purpose, population/setting, intended users, outcome horizon, consequences of
decisions/errors, data source and applicable governance statements. Unknown items
must remain explicitly missing rather than being fabricated. Saved configurations
are reusable; these sample scripts prefill their own fixture-specific context.
