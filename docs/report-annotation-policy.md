# Evidence-driven report text

Reviewed 3 November 2026. Report annotations have three categories:

| Category | Source | Display |
|---|---|---|
| `data_warning` | Observed counts, undefined denominators, missingness, observed decision collapse or other assessed data support | Visible warning; small-group badges and warnings remain |
| `method_use` | Actual applied method, recorded estimator or executed component metadata | Short caption or collapsible details; actual execution failures remain visible |
| `user_input` | Configuration, attestations or imported free-form context | Supplied text in blue; imported unclassified context is explicitly unverified |

The renderer does not infer fitting history from a task name, model name or
configuration request. Missing preprocessing, calibration or threshold provenance
remains unrecorded. Executing services can record the components they actually
fit. “Toolkit preprocessing fit” describes only those components, not an unseen
upstream pipeline. Supplied statements are declarations, not verified execution.

## Review decisions

| Previous text | Decision |
|---|---|
| “Untouched test split”; “model/preprocessing fit training only” | Remove from generic captions. Show recorded component fitting partitions once in collapsible analysis details. |
| “Thresholds fit on validation”; “prespecified, no tuning” | Do not infer from task. Use recorded threshold-selection metadata. |
| “Event=0 is censoring”; “not reverse-KM follow-up” | Remove repeated prose. Cohort tables retain precise event/duration labels; encoding must be recorded by its producer if needed. |
| Calibration diagonal | Retain a short reliability-diagram interpretation, owned by plot-method metadata. |
| KM calibration bins/horizon | Only show when explicit estimator, binning, horizon and unit metadata exist. A survival task label alone is insufficient. |
| “Clinically useful” from a decision curve | Remove the clinical endorsement. Display estimated net benefit and its recorded threshold. |
| General equity, deployment and preprocessing cautions repeated in sections | Remove duplication; retain one short report-use note and applicable method-specific assumptions. |
| Small groups, undefined rates, convergence problems, incompatible methods | Retain warnings from assessed data or actual method results. Duplicate failure reasons already shown in comparison tables are not repeated. |
| User context and attestations | Preserve supplied wording and colour. Supplied analysis notices are collapsible. |

Metric names, axes and ordinary table headings remain presentation labels. They
do not claim knowledge of a model's training pipeline. Generic method definitions
are maintained in `reporting/notes.py`; they are selected by actual calculations
or explicit estimator metadata. Detailed method references remain expandable.

## Record annotations

```python
from cft.reporting.notes import add_note, record_execution

add_note(bundle, 'data_warning', 'missing.sex', 'data',
         'Sex is missing for 12 records.', 'data_quality.sex', severity='warning')
# Only an executing service that knows these facts should record them:
record_execution(bundle, model_fit='training', preprocessing_fit=None)
```

Use `reporting.notes` for supplied context. Its category is always `user_input`,
even if the supplied object requests a computed category:

```yaml
reporting:
  notes:
    - section: model
      text: Model training occurred at the source institution; preprocessing details are unavailable.
```

`EvidenceBundle.report_notes` serializes category, source, section, severity and
text. Free-form older evidence records have no verified note provenance; the
renderer treats them as imported context. It never upgrades those strings into
verified component-fitting facts. Empty model/threshold metadata remain unknown.

## Refresh existing reports

```powershell
python scripts/refresh_report_presentations.py --roots output/clinical_intervention_reports_20261102 output/new_task_baselines_20261102 output/nonbinary_interventions_20261102
```

This regenerates standard HTML and its named copies from saved evidence, without
model fitting or metric recalculation. Original evidence/configuration/predictions
remain unchanged. A separate `presentation_refresh.json` records input/output
hashes. Earlier scientific results are not relabelled as new evaluations.
PDF export uses the same HTML template; an existing PDF requires re-exporting to
receive presentation changes.
