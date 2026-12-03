# Preparing the first PyPI release

The release candidate is **clinical-fairness-toolkit 0.4.0**, with Python import
and command-line name `cft`. The CLI and local web app are included; optional
extras supply plotting, the app, survival libraries and PDF support. The package
and source use the MIT licence.

On 4 November 2026, the public PyPI and TestPyPI JSON endpoints returned 404 for
this project name. This is an availability check, not a reservation. No package
has been uploaded as part of this preparation.

## Account and repository setup

1. In GitHub repository settings, make `main` the default branch. It now contains
   the release code; `master` was the previous default. Make the repository public
   when ready to provide the advertised public source and documentation. Anonymous
   GitHub access was unavailable during this preparation.
2. Sign in to your PyPI account, with verified email and two-factor authentication.
   TestPyPI has a separate account and publisher configuration.
3. Create GitHub environments named `testpypi` and `pypi`. Restrict publishing to
   `main` and configure required reviewers where your account/repository plan
   supports them.
4. Under your PyPI account's **Publishing** page, add a pending GitHub publisher:

   | Field | Value |
   |---|---|
   | PyPI project name | `clinical-fairness-toolkit` |
   | GitHub owner | `NicholasMcCarthy` |
   | Repository | `clinical-fairness-toolkit` |
   | Workflow filename | `publish.yml` |
   | Environment | `pypi` |

   Repeat on TestPyPI with environment `testpypi`. The workflow uses short-lived
   OIDC credentials; no API token needs to be placed in the repository or chat.
   A pending publisher creates the project on the first upload and does not
   reserve its name beforehand.

References: [PyPI pending publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/),
[PyPA publishing guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/).

## Build and inspect locally

From a clean checkout of `main`, using the `cft` environment:

```powershell
python -m pip install build twine
python -m build --outdir dist/0.4.0
python -m twine check --strict dist/0.4.0/*
```

The output must contain exactly one wheel and one source archive. Inspect the
metadata, README rendering, bundled default configs, framework profiles and
licence. Rebuild a wheel from the source archive as well as directly from the
checkout. Do not mix older distributions into the upload directory.

The [installed-package acceptance runner](release-acceptance.md) checks the CLI
and app across all four tasks. Its optional survival/PDF run covers the full
input matrix. Public example reports retain their recorded calculation versions.

## TestPyPI, then PyPI

The `Publish Python package` workflow is **manual only**. Pushing to `main` does
not upload a package. In GitHub Actions choose **Run workflow**, branch `main`,
version `0.4.0` and target `testpypi`. The workflow runs the existing Windows/Linux
validation matrix, builds distributions, checks metadata and retains hashes and
the exact source commit before the environment-controlled upload.

Verify the TestPyPI installation in a fresh environment. Install dependencies
from normal PyPI first, then install only CFT from TestPyPI:

```powershell
python -m venv output/testpypi-check
output/testpypi-check/Scripts/python.exe -m pip install ".[plots,demo,survival,pdf]"
output/testpypi-check/Scripts/python.exe -m pip uninstall -y clinical-fairness-toolkit
output/testpypi-check/Scripts/python.exe -m pip install --no-deps --index-url https://test.pypi.org/simple/ clinical-fairness-toolkit==0.4.0
output/testpypi-check/Scripts/python.exe -m pip check
```

Run the installed smoke/acceptance checks from a different directory with `-I`,
using that environment's Python. PDF export still needs platform font/graphics
libraries. Avoid a combined TestPyPI/PyPI `--extra-index-url`: dependencies should
come from their normal index.

After checking TestPyPI, run the same workflow on the reviewed commit with target
`pypi`. Confirm the public project and a clean install. Uploaded version/file
identities cannot be reused for corrected artifacts; a code correction needs a
new version. Create `v0.4.0` and the GitHub release against the exact commit in the
successful upload's manifest, attaching its wheel and source archive. Retain the
manifest and validation results with the release record.

User installation after publication:

```powershell
python -m pip install "clinical-fairness-toolkit[plots,demo]"
cft --help
cft-app
# Optional survival and PDF features:
python -m pip install "clinical-fairness-toolkit[survival,pdf]"
```

## Release boundaries

This is a software release, with illustrative clinical audits. Method capability
means implemented and software-tested, not clinical validation. Existing limits
on uncertainty, censoring assumptions and clinical interpretation remain in the
[report gap review](report-gap-review-20261103.md). Publishing does not rerun or
relabel the historical examples or publication study.
