# Standard descriptive and partial reports

[Open the example index](index.html). There are two examples for each task:
dataset-only and predictions with deliberately withheld outcomes. All records and
scores are **explicitly synthetic**. These are input-contract demonstrations,
separate from the primary clinical benchmark reports in `../reports/`.

Reproduce inputs, saved configurations and standard HTML/PDF reports from the
repository root:

```powershell
python scripts/generate_partial_example_reports.py --pdf
```

The PDF extra/platform libraries are optional; omit `--pdf` for HTML. Survival
descriptions work without optional survival packages, with dependent estimates
marked unavailable. Install the survival extra to reproduce the KM estimates in
the committed examples. No model is trained by this script. Prepared input tables
and working evidence stay under ignored `output/partial_examples/`.

`configs/` contains the full modular configs, and `availability/` contains portable
coverage/availability records. Individual reports can be regenerated with
`cft report --config "examples/partial_reports/configs/BINARY_DATASET_ONLY.yaml" --pdf`
after preparing their inputs. The manifest hashes the exported HTML/PDF files.

Counts, class prevalence, regression outcome distributions and observed survival
summaries describe the supplied records. Outcome-free model inputs retain
appropriate prediction/selection summaries while outcome-dependent metrics are
explicitly unavailable. No clinical suitability or approvals are asserted.
