# Standard clinical fairness examples

Open [index.html](index.html) for all 21 HTML/PDF reports covering ten clinical
task/dataset configurations and their prespecified baseline models. Configurations
are in `configs/`. The manifest records calculation software, source evidence and
config hashes, exported HTML/PDF hashes, input provenance and method states.
These examples illustrate software behaviour; they are not clinical validation.

The committed examples preserve the completed 3 November 2026 calculations.
They were re-rendered with current evidence labels and the standard renderer;
their manifest explicitly records that no models were refitted for this export.
Raw datasets, individual prediction tables, executable models and caches are not
included. Institutional approvals and deployment suitability are not asserted.

From the repository root, with compatible optional dependencies installed:

```powershell
python -m pip install -e ".[plots,demo,survival,pdf,fairlearn,aif360,ucimlrepo]"
python scripts/generate_clinical_example_reports.py --output output/public_examples --download --comparisons --max-interventions 13 --tune --pdf --publish-to examples/reports
```

This is the fresh reproduction path: it downloads public sources as needed,
trains/tunes each configured baseline, fits postprocessors only on validation,
and produces standard HTML/PDF reports. It stops on incomplete model runs.
Methods without data/dependency support retain explicit statuses. Results can
vary with dependency/platform versions; timestamps and PDF bytes need not match.
The maximum of 13 includes the binary operating-floor examples requested in
addition to the original ten comparisons. Selection is prespecified, never based
on test performance. Native task defaults remain baseline-only.

All task matrices run serially. The current interpreter is used by default; an
optional `--survival-python /path/to/python` selects a compatible isolated
survival environment without embedding a machine-specific path in the script.
`--tasks regression` limits a run. `--reuse-evidence` is an explicit export-only
mode for a completed working directory; it does not reproduce calculations.

Each saved config can also run individually:

```powershell
python -m cft.cli report --config "examples/reports/configs/REGRESSION_MEPS_EXPENDITURE _ TWEEDIE.yaml" --pdf
```

Source terms and clinical target definitions are recorded in the dataset configs
and [task flow documentation](../../docs/task-flows.md). Data downloads are not
required by the test suite. PDF export uses the same HTML and print stylesheet;
platform font/graphics libraries are required (see the main README).
