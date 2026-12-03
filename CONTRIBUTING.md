# Contributing

Use a short-lived `codex/feat-*` or `codex/fix-*` branch from the active integration
branch. Keep changes scoped and describe the problem, resulting behaviour and
validation in the pull request. Do not commit raw patient data, executable model
files, credentials or working outputs. Curated public report examples belong in
`examples/reports/` with their saved configs and manifest.
Keep private cohort analyses, manuscripts and derived results in their own
study workspace. Use documented public sources or independently simulated
data for toolkit examples.

Install Python 3.10–3.12 and `python -m pip install -e ".[test,plots,demo]"`.
Use a compatible environment with `[survival]` for optional survival checks.
Run `python -m pytest tests/`; tests must not require public downloads. Build the
wheel/source archive with `python -m build`. After installing the wheel in a
fresh environment, change to an unrelated directory and run
`python -I /path/to/scripts/installed_smoke.py --expected-prefix /path/to/environment --app`.
Add `--require-survival --pdf` when those extras are installed.

Preserve native task semantics, held-out evaluation and explicit method states.
Never train preprocessing/models on evaluation records or tune/select with test
results. New interventions need an explicit task contract, primary references,
tests for inference without evaluation labels, capability registration and
documented assumptions. Software validation is not clinical validation.
See `AGENTS.md` and `docs/native-postprocessing.md` for architecture/boundaries.

Keep report annotations sourced to observed data, executed method metadata or
supplied context. Unknown history and undefined subgroup rates remain explicit.
Do not add dataset-specific diagnostics to the general report. Changes to saved
public examples must use the standard builder and preserve calculation versus
presentation provenance; see `examples/reports/README.md`.
