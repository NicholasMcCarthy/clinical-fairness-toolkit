# CFT 0.4.0 native post-processing and regression reporting

The clinical task workflows now support optional native post-processing
comparisons. Multiclass classification has joint transition LP, KL
FairProjection, DP transport/linear programming and attribute-aware LinearPost.
Regression has weighted quantile repair, partial repair and group conformal
intervals. Survival has finite-auditor pseudo-observation multicalibration and
KM-sampling CSD calibration. EquiSurv curve averaging is available as a numerical
API, with its native report path explicitly incompatible with audit-excluded
models.

Baseline remains the default. Adjustments fit validation only and comparisons
use the untouched test cohort. Missing support, incompatible sampling contracts
and numerical failures remain explicit. Clinical validation is not inferred
from capability status. See [method contracts and references](native-postprocessing.md).

Regression subgroup sections now contain paired error-magnitude and signed-bias
plots for primary, secondary and intersectional groups. Native comparison
tables use task-specific metrics and directional highlights, accompanied by
trade-off plots. Binary report and result interfaces remain intact.

Ten complete modular dataset configs are saved under `configs/datasets/`, with
source-derived context and unfilled institutional declarations. Ten research
comparison profiles are under `configs/comparisons/`. The clinical workspace
loads those dataset defaults and preserves the selected model.

MEPS expenditure now uses DUID as the default partition key; FAMIDYR is a reused
family letter. SUPPORT2 binary defaults exclude the source's earlier-model
scores and average TISS over days 3–25. Old processed binary caches must be
rebuilt; the standalone clinical dataset configs request rebuilding.

Earlier publication experiments and reports remain evidence of their recorded
software/configuration versions. They are not relabelled as results for these
new interventions.

The clinical binary surface includes strict Fairlearn/AIF360 adapters and
operating-floor comparisons. EquiSurv also accepts explicit external source-model
curve bundles with a paired baseline; see [integration instructions](clinical-intervention-comparisons.md).

## Release hardening

Subsequent work adds [partial reports and dataset-only audits](partial-reports.md)
for all four tasks in both interfaces, with metric reasons/usable counts and
[synthetic standard examples](../examples/partial_reports/index.html). Missing
evidence no longer implies that every audit must fail; invalid contracts remain
errors. Partial audits do not execute intervention comparisons.

- Distribution name: `clinical-fairness-toolkit`; import/CLI: `cft`. Python
  3.10–3.12, MIT licence and software citation. No PyPI publication is implied.
- The installed wheel includes framework profiles and canonical default configs.
  `cft-app` launches the clinical workspace on localhost by default.
- CLI and app accept frozen models or mapped prediction CSVs for every task.
  External audits never fit preprocessing/models, require explicit trusted-model
  acknowledgement, and separate calibration/censoring reference from evaluation.
  See [input contracts](external-inputs.md). Context-only configs can combine with
  CLI role flags; complete saved configs remain supported.
- App result locations are unique per session/config/model/run. Changed inputs or
  context invalidate download readiness; earlier model reports are preserved.
- Framework labels describe evidence rather than claiming checklist completion.
  Missing overall/subgroup uncertainty remains partial; names do not prove model
  development history. Absolute fairness-gap grades are not assigned implicitly.
- Public standard examples include HTML/PDF, portable configs, hashes and explicit
  calculation/presentation provenance. Fresh generation and explicit export-only
  reuse share one script. No developer-specific survival interpreter is embedded.
- CI covers source tests, wheel/source builds and installed-package smoke checks,
  including an optional survival/PDF job. Contribution and security guidance are
  supplied. Remote CI and publication remain separate release gates.


## PyPI release preparation

The release code is on `main`. Package metadata links and README links target
that branch. The manual `Publish Python package` workflow defaults to TestPyPI,
runs the full validation matrix before building, and uses environment-bound
Trusted Publishing. No package is uploaded on a normal push. Account setup,
artifact inspection and the first-release sequence are in the
[PyPI release guide](pypi-release.md).
