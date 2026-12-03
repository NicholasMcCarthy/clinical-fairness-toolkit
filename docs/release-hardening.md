# CFT 0.4.0 release-hardening record

3 November 2026. Integration branch: `codex/release-hardening`.

The starting toolkit state was committed/pushed as `e1fe486` on `v0.2.0`.
The publication drafts were separately committed/pushed as `d49159b` in
`cft-publication`; manuscripts were not rewritten during this hardening pass.
No repository visibility setting, release tag or PyPI publication was changed.

## Implemented blocker fixes

| Concern | Result | Feature/fix commit |
|---|---|---|
| Distribution/installability | `clinical-fairness-toolkit` distribution; `cft` import/CLI; packaged default YAML and framework profiles; MIT licence; installed `cft-app` entry point | `954102a` |
| App result collisions | Session/config/model/run isolation; input/context content identity invalidates stale downloads | `21c2e43` |
| Evidence overclaiming | Computed evidence distinguished from declarations; missing overall/subgroup uncertainty remains partial; no implicit absolute fairness-gap grades | `302415c` |
| Executable model trust | Deserialization gated before execution; CLI/config/app acknowledgement; replacement-file acknowledgement reset | `0006f04`, `af3dd8b` |
| Frozen model/prediction inputs | One CLI/clinical-app service across four tasks; no preprocessing/model refits; explicit role/class/curve contracts; invalid external modes cannot fall back to training | `31942a3` and subsequent contract/validation fixes |
| Public examples/reproduction | Standard HTML/PDF, portable saved configs and manifest; one script; current interpreter default; explicit calculation reuse and incomplete-run checks | `883a290` |
| Release hygiene | CI, installed-wheel smoke, source-archive checks, contribution/security/citation files and refreshed active documentation | Release-validation branch |

PyPI returned 404 for the proposed project name when checked on this date. That
means no registered project was returned; it neither reserves the name nor
guarantees a future publication will be accepted.

## Verification completed locally

- Main environment: **336 passed, 13 skipped** (`python -m pytest tests/`).
  Python 3.11.15, scikit-learn 1.4.2, pandas 3.0.3. Remaining warnings concern
  pandas future string selection and a deprecated retained research fallback;
  the latter is excluded from the curated clinical surface.
- Compatible isolated survival environment: **44 passed** across survival
  reporting, native postprocessing and external audits.
- Wheel and source archive built successfully using the PEP 517 setuptools
  backend; the wheel also builds from the extracted source archive.
- From an unrelated working directory, isolated Python imports were verified to
  come from the unpacked wheel, not the editable checkout. Bundled profiles and
  all four benchmark plans load. Model and prediction-file report metrics agree
  for binary, multiclass, regression and CoxPH survival inputs. The installed
  clinical app loads and matching standard PDF export succeeds.
- All **21 standard HTML/PDF pairs** are committed with configs and matching
  manifest hashes. PDF text was checked for all files; representative pages from
  every task were rendered and visually inspected, including model details and
  tables. Original calculation evidence was not modified by public export.

The examples preserve their recorded calculations; the manifest identifies the
export as presentation reuse. A fresh full clinical benchmark was not refitted
as part of the hardening pass. The documented single-script fresh-run path remains
available. Unit tests do not require public dataset downloads.

## Remaining release gates and next review

CI is configured for Linux/Windows Python 3.10–3.12 plus optional survival/PDF
checks. Hosted CI results require confirmation after push; local verification is
not represented as a completed hosted matrix. Publishing a package and changing
repository visibility are separate release decisions.

Outcome-free and dataset-only auditing were subsequently implemented across all
four tasks in both interfaces; see [partial audits](partial-reports.md) and the
[report gap review](report-gap-review-20261103.md). General uncertainty
improvements, additional model/event-process contracts and the online clinical
fairness textbook remain further work. Existing intervention statuses indicate
software execution/support, not clinical validation. See [backlog](BACKLOG.md),
[input contracts](external-inputs.md) and [example reproduction](../examples/reports/README.md).
