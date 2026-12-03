# Results and Discussion

> Historical assessment/example. CFT 0.3.0 task defaults and implemented behavior are documented in [task-flows.md](task-flows.md) and [product_status.md](product_status.md). Statements about planned features or default matrices below describe the original assessment date.

This document reports the current benchmark and the four supplementary
experiments, then preserves the earlier (pre-correction) findings in a clearly
separated section for later comparison. The benchmarking process, dataset and
method selection, tuning, and interpretation cautions are documented in
[methodology.md §1a](methodology.md).

- **Current results** (below): the single-attribute benchmark
  (`tuned_benchmark_single.yaml`), 12 datasets, 62 methods (excl. deprecated
  DRO), 2 models, 3 seeds (5,868 usable runs), plus the proxy-visibility,
  gap-closure-direction, marginal-vs-intersectional, and Folktables
  distribution-shift experiments; and the new statistical inference
  (paired bootstrap, Wilcoxon+FDR, Beta-Binomial, MDE, DCA).
- **Previous results** (further down): retained verbatim intent, with an
  introductory paragraph listing exactly what changed and why.

---

## Current results

### 1. Benchmark overview

The matrix covers `logreg` and `hgb` over three seeds (42, 1337, 9001). All
gaps are computed with the `min_group_n = 30` floor and NaN semantics for
empty denominators, so they are comparable across datasets and consistent with
the literature. Baseline operating points (mean over models/seeds) anchor every
per-family comparison:

| Dataset | Baseline AUROC | Baseline EO gap | Baseline DP gap |
|---|---|---|---|
| Adult | 0.917 | 0.418 | 0.375 |
| COMPAS | 0.717 | 0.431 | 0.394 |
| Folktables Income | 0.885 | 0.265 | 0.335 |
| Folktables Employment | 0.873 | 0.093 | 0.134 |
| Folktables Health Ins. | 0.665 | 0.365 | 0.319 |
| German Credit | 0.775 | 0.146 | 0.086 |
| Diabetes (UCI) | 0.646 | 0.268 | 0.159 |
| Heart Failure | 0.872 | 0.000 | 0.000 |
| SUPPORT2 | 0.890 | 0.096 | 0.125 |
| Bank Marketing | 0.927 | 0.092 | 0.637 |
| Credit Card | 0.745 | 0.101 | 0.075 |
| Synthetic | 0.770 | 0.238 | 0.295 |

Heart Failure shows a zero baseline gap because, after the size floor, only one
group clears the threshold on this ~300-row dataset — a reminder that small
clinical registries can leave fairness *undefined* rather than *satisfied*.

### 2. Fairness–utility by method family

Averaging the *within-dataset relative reduction* in the EO gap (positive =
gap shrunk) and the AUROC cost (positive = AUROC dropped) across datasets:

| Family | Mean EO-gap reduction | Mean DP-gap reduction | Mean AUROC drop |
|---|---|---|---|
| AIF360 | **0.58** | 0.57 | 0.000 |
| Counterfactual | 0.29 | 0.31 | 0.054 |
| Training reweight | 0.19 | 0.24 | 0.006 |
| Threshold postproc | 0.14 | **0.41** | 0.001 |
| Fairlearn | 0.14 | 0.33 | 0.000 |
| Deferral | −0.02 | 0.01 | −0.008 |

Reading this table with the direction-of-closure results (below) is essential:

- **AIF360 postprocessing gives the largest gap reductions at ~zero AUROC cost**,
  but only runs on the binary-group datasets, and — as the direction analysis
  shows — a chunk of that reduction is leveling-down.
- **Threshold postprocessing is the best DP reducer** at essentially no AUROC
  cost, and is the pragmatic default for binary and multi-group settings alike.
- **Deferral does not reduce the *population* gap** (it slightly raises average
  AUROC by abstaining on hard cases); its value is on the retained subset and
  as a triage mechanism, not as a gap-closing postprocessor.
- **The counterfactual family's headline reductions are misleading in the
  aggregate.** `cf_dro_kl` posts a 1.00 EO-gap reduction with a 0.31 AUROC drop
  — i.e. it drives the gap to zero by collapsing the score toward a constant.
  This is the single clearest example of why gap magnitude alone is an
  inadequate metric.

### 3. Direction of gap closure (leveling up vs down)

Across 5,583 runs with a classifiable direction (the remaining ~40% were
`undetermined`, dominated by intersectional runs where advantaged/disadvantaged
group identity could not be assigned cleanly):

| Direction | Share of classifiable runs |
|---|---|
| leveling down | **28.5%** |
| mixed | 24.2% |
| unchanged | 21.3% |
| leveling up | 16.7% |
| widened | 8.9% |
| reordered | 0.4% |

Methods are **1.7× more likely to close a gap by leveling down than by leveling
up.** The worst offenders are exactly the aggressive robust/worst-case methods:

- `aif360_eodds_lp` (61% leveling down), `cf_dro_kl` (58%),
  `postproc_min_specificity` (47%), `cf_worstcase_min` (45%),
  `postproc_min_ppv` (43%).

The methods that most often **level up** are the clinical-floor and
opportunity-preserving ones:

- `postproc_min_npv` (57% leveling up),
  `postproc_min_sensitivity_reject_error` (46%),
  `postproc_dp_slack_opt` (34%), `thresh_dp` (31%).

**Takeaway:** in clinical risk prediction, leveling down means withholding
positive predictions (and hence care) from the advantaged group to equalize.
The families that look best on raw gap reduction (worst-case, aggressive DRO)
are disproportionately the ones achieving it the wrong way. Clinical-floor
constraints (`postproc_min_sensitivity/npv`) are the ones that preferentially
raise the disadvantaged group.

### 4. Validation → test generalization (winner's-curse audit)

For the two validation-tuned methods (`cf_avg`, `cf_dro_kl_constrained`), across
672 audited runs:

- **Mean shrinkage 0.92** (median 0.91): most of the validation EO-gap
  improvement survives on test.
- Only **7.9%** of runs reversed on test (improvement became degradation);
  **42%** actually did *better* on test than validation.
- `cf_dro_kl_constrained` generalizes best (mean shrinkage 1.12, median 0.97);
  `cf_avg` is slightly more optimistic on validation (mean 0.88).
- The ε utility constraint held on test in **100%** of applicable runs.

**Takeaway:** the constrained selection rule (ε-bisection on validation utility)
is not badly overfit — the winner's curse is real but small, and the utility
guarantee transfers. This is the positive counterpart to the leveling-down
warning: constrained-DRO's *guarantee* is trustworthy; its *unconstrained*
sibling's gap-zeroing is not.

### 5. Marginal vs intersectional interference (gerrymandering)

Running each single-attribute-targeted mitigation and measuring the change in
both the marginal gap and the intersectional gap (`interference =
Δintersectional − Δmarginal`; positive with an improved marginal = the
gerrymandering signature). Six of the 25 dataset×method cells are clear
gerrymandering:

| Dataset | Method | Marginal Δ | Intersectional Δ |
|---|---|---|---|
| Adult | `fairlearn_eopp` | −0.11 (better) | +0.11 (worse) |
| Adult | `postproc_eopp_slack` | −0.09 (better) | +0.11 (worse) |
| Folktables Income | `fairlearn_eopp` | −0.06 (better) | +0.16 (worse) |
| Folktables Income | `cf_avg` | −0.02 (better) | +0.05 (worse) |
| Folktables Income | `postproc_dp_randomized` | −0.01 (better) | +0.06 (worse) |
| Folktables Income | `postproc_ot_repair` | −0.01 (better) | +0.04 (worse) |

Notable counter-cases: on Adult, `postproc_dp_randomized` and
`postproc_ot_repair` *improved* the intersection while barely touching the
marginal (negative interference) — distribution/score-repair methods can help
subgroups the marginal target ignores. On Diabetes, EO-targeted methods
happened to reduce the intersectional gap substantially (secondary attribute
correlated with the primary).

**Takeaway:** equal-opportunity methods that optimize a single marginal
attribute (`fairlearn_eopp`, `postproc_eopp_slack`) are the most prone to
worsening intersectional subgroups on the large datasets — a concrete instance
of Kearns et al. (2018). Score-repair methods are comparatively robust to it.
Any deployment that cares about intersectional fairness must **measure it
directly**, not infer it from the marginal.

### 6. Proxy-strength visibility

Sweeping the synthetic `proxy_strength ∈ [0,1]` knob (A's total label effect held
fixed, routed increasingly through an observable proxy), mean over 3 seeds:

| proxy_strength | A-probe AUC | flip-Δ | Δ_OT | AUROC |
|---|---|---|---|---|
| 0.00 | 0.48 | 0.392 | 0.395 | 0.79 |
| 0.20 | 0.60 | 0.320 | 0.335 | 0.77 |
| 0.40 | 0.68 | 0.233 | 0.286 | 0.77 |
| 0.60 | 0.75 | 0.152 | 0.258 | 0.76 |
| 0.80 | 0.82 | 0.083 | 0.246 | 0.77 |
| 1.00 | 0.87 | 0.031 | 0.250 | 0.78 |

As the attribute hides in the proxy, the **probe AUC rises** (A becomes more
recoverable from non-sensitive features), **flip-Δ collapses toward 0** (the
model can drop its explicit A input and lean on the proxy, so flipping A barely
moves the score), while **Δ_OT stays elevated** (transport moves the proxy
*with* the attribute). Model AUROC is flat throughout, confirming the routing
change — not a capacity change — drives the effect.

**Takeaway:** flip-based counterfactual sensitivity is **blind to
proxy-mediated dependence** exactly when it matters most. If A is available at
deployment, the transport counterfactual (`cf_transport`, Δ_OT) is the honest
sensitivity measure; flip-Δ alone can certify a model as "insensitive to A"
while it discriminates entirely through proxies.

### 7. Folktables distribution shift (deployment realism)

Base model trained and each method tuned on **California 2018**; the frozen
method is evaluated in-distribution (CA→CA) and out-of-distribution on
FL/MI/NY/TX 2018, mean over 2 seeds. *(These results supersede an earlier run in
which a base-artifact cache bug returned identical metrics for every deploy
state; the cache is now cleared per assembled split.)*

| Method | AUROC (in→OOD) | EO gap (in→OOD) | DP gap (in→OOD) | Coverage |
|---|---|---|---|---|
| baseline | 0.907 → 0.884 | 0.053 → 0.062 | 0.134 → 0.173 | — |
| cf_dro_kl_constrained | 0.907 → 0.884 | 0.053 → 0.062 | 0.134 → 0.173 | — |
| postproc_eopp_slack | 0.907 → 0.884 | 0.062 → 0.079 | 0.132 → 0.175 | — |
| postproc_ot_repair | 0.899 → 0.872 | 0.086 → 0.057 | **0.000 → 0.021** | — |
| deferral_delta | 0.919 → 0.903 | **0.027 → 0.027** | 0.090 → 0.101 | 0.90 → 0.85 |

Transfer deltas (OOD − in-distribution):

- **Utility erodes uniformly** (~−0.023 AUROC) across all methods — this is
  covariate/label shift on the base model, which no inference-time layer fixes.
- **`postproc_eopp_slack` transfers *worst* on fairness**: its EO gap grows the
  most off-distribution (+0.017), because the group thresholds were tuned to the
  CA conditional distribution and no longer match. On some deploy states it ends
  up *worse than baseline* (e.g. FL EO 0.085 vs baseline 0.069).
- **`cf_dro_kl_constrained` is inert here** — with the ε constraint binding, the
  tuned knob left predictions at baseline on CA, so it neither helps nor hurts
  off-distribution. Its "robustness" did not translate into a fairness gain
  under this covariate shift.
- **`postproc_ot_repair` holds its DP repair** reasonably (DP stays near 0,
  drifting only to ~0.02) but at a persistent AUROC cost and with a higher
  worst-group ECE.
- **`deferral_delta` is the most shift-robust fairness behavior**: EO gap stays
  at 0.027 in and out of distribution, and it *raises* AUROC on the retained
  set. Its coverage drifts down (0.90 → 0.85), correctly abstaining more when
  the input distribution moves — an auditable, self-throttling response to
  shift.

**Takeaway:** tuned group-threshold fairness does **not** transfer; it can
invert to a fairness *penalty* on a new population and must be re-tuned per
deployment. Δ-based deferral is the standout: its fairness behavior is stable
under shift and its coverage acts as a built-in distribution-shift alarm. This
is the deployment-realism case for triage-style policies over static threshold
surgery.

### 8. Statistical inference (paired bootstrap + Wilcoxon + FDR)

All method-vs-baseline claims below are based on **paired stratified
bootstrap** CIs on the difference (method − baseline), computed from
per-sample predictions on the same test rows. Wilcoxon signed-rank tests
with **Benjamini-Hochberg FDR correction** are used for family-level claims
across datasets. See [methodology.md](methodology.md) for the variance
decomposition and prior choice.

**Which methods significantly reduce fairness gaps?**

Across 714 method×dataset cells (61 non-baseline methods × ~12 datasets,
averaged over seeds), with paired bootstrap 95% CIs:

- **194 cells** show a significant EOpp-gap *reduction* (CI entirely < 0);
  **38 cells** show a significant *increase* (CI > 0).
- **368 cells** show a significant DP-gap reduction; **40** show a
  significant increase.
- The 5:1 reduction-to-increase ratio confirms that the benchmark methods
  move fairness in the intended direction far more often than they hurt it,
  but the 38–40 increase cells are a concrete warning: some methods
  *worsen* specific gaps on specific datasets, and per-dataset testing is
  mandatory.

**Top methods by number of datasets with a significant EOpp-gap reduction
(paired bootstrap CI excluding zero):**

| Method | Datasets with sig. EOpp reduction |
|---|---|
| `postproc_min_npv` | 10 / 12 |
| `postproc_eopp_randomized` | 7 / 12 |
| `postproc_cost_sensitive` | 7 / 12 |
| `thresh_eopp` | 6 / 12 |
| `postproc_eodds_slack_opt` | 6 / 12 |
| `postproc_eopp_reject_error` | 6 / 12 |
| `postproc_min_sensitivity_reject_error` | 6 / 12 |

**Top methods for DP-gap reduction:**

| Method | Datasets with sig. DP reduction |
|---|---|
| `thresh_eopp` | 9 / 12 |
| `postproc_eopp_slack_opt` | 9 / 12 |
| `postproc_eodds_randomized` | 9 / 12 |
| `postproc_dp_randomized` | 9 / 12 |
| `postproc_dp_slack_opt` | 9 / 12 |
| `postproc_min_specificity` | 9 / 12 |

**Wilcoxon family-level tests (BH-FDR < 0.05, across datasets):**

Only **6 methods** survive FDR correction for EOpp-gap reduction:
`cf_avg`, `cf_swap`, `postproc_min_npv`, `reweight_aif360`,
`fairlearn_eodds`, `postproc_eodds_slack_opt` (all p_FDR < 0.05).
For DP-gap reduction, **37 methods** survive FDR, reflecting that DP is
easier to reduce than EOpp (more degrees of freedom in threshold
adjustment).

**Takeaway:** the per-cell bootstrap reveals a nuanced picture that
aggregate tables mask. `postproc_min_npv` and `postproc_cost_sensitive`
are the most *broadly* effective EOpp reducers; `thresh_eopp` and
`postproc_dp_slack_opt` are the most broadly effective DP reducers. But
no single method achieves significant gap reduction on all 12 datasets,
and the 38 EOpp-increase cells confirm that **per-dataset validation is
not optional**.

### 9. Clinical utility: AUPRC and decision curve analysis

AUROC is demoted to a supplementary discrimination check. The primary
utility metrics are **AUPRC** (imbalance-robust discrimination) and
**net benefit** (decision curve analysis; see methodology.md for
rationale).

**AUPRC by method family** (mean across datasets/models/seeds):

| Family | AUPRC | AUROC | EOpp gap | DP gap |
|---|---|---|---|---|
| Deferral | **0.656** | 0.813 | 0.218 | 0.260 |
| Baseline | 0.651 | 0.807 | 0.228 | 0.267 |
| Fairlearn | 0.651 | 0.807 | 0.179 | 0.159 |
| Postproc | 0.650 | 0.807 | 0.160 | 0.138 |
| CF | 0.646 | 0.804 | 0.199 | 0.222 |
| Training reweight | 0.643 | 0.801 | 0.176 | 0.203 |
| AIF360 | 0.628 | 0.807 | 0.078 | 0.082 |

Deferral leads on AUPRC because it abstains on hard cases, concentrating
discrimination power on the retained set. AIF360 achieves the smallest
gaps but at measurable AUPRC cost. Threshold postprocessing and Fairlearn
achieve gap reductions at **no AUPRC cost** — the best clinical tradeoff.

**Decision curve analysis** across the standard threshold range
(pt ∈ [0.01, 0.50]): net benefit differences between methods and baseline
are small (±0.003) when averaged across all thresholds and datasets. The
methods that most consistently **improve** net benefit are
`postproc_dp_slack_opt` (7/12 datasets), `postproc_min_sensitivity_reject_error`
(7/12), and `postproc_min_npv` (6/12). However, **362 method×dataset cells
show significant NB *loss*** (paired bootstrap CI > 0 for NB delta), versus
117 with significant NB *gain*. This 3:1 loss-to-gain ratio means most
fairness interventions carry a clinical utility cost — honest DCA reporting
is essential, not just gap reporting.

**Takeaway:** fairness improvements are not free. The clinical cost is
real and quantifiable via DCA. The methods that improve fairness *and*
clinical utility simultaneously are rare and predominantly clinical-floor
constraints (`postproc_min_npv`, `postproc_min_sensitivity_reject_error`)
— methods designed to *raise* the floor rather than *lower* the ceiling.

### 10. Small-sample regime and minimum detectable effect

The minimum detectable TPR-gap effect (MDE) at 80% power, α=0.05,
quantifies which datasets can support a fairness claim and which cannot:

| Dataset | n_test | MDE (TPR gap) | Interpretation |
|---|---|---|---|
| Heart Failure | 61 | **0.61** | Cannot detect gaps < 0.61 |
| German Credit | 150 | **0.66** | Cannot detect gaps < 0.66 |
| Bank Marketing | 9,043 | 0.27 | Moderate power (bottleneck: small age groups) |
| Diabetes | 20,353 | 0.24 | Moderate power (bottleneck: small race subgroups) |
| Synthetic | 1,000 | 0.13 | Adequate |
| SUPPORT2 | 1,822 | 0.11 | Adequate |
| Adult | 9,045 | 0.07 | Good |
| Credit Card | 6,000 | 0.07 | Good |
| Folktables Income | 39,134 | 0.02 | Excellent |
| Folktables Health Ins. | 75,765 | 0.02 | Excellent |
| Folktables Employment | 75,765 | 0.02 | Excellent |
| COMPAS | 1,235 | NaN | MDE undefined (Native American: 0 positives) |

Heart Failure (MDE = 0.61) and German Credit (MDE = 0.66) **cannot
distinguish any real fairness gap from noise** — their per-group positive
counts (8–9 for HF, 5–10 for German Credit's smaller groups) yield
Jeffreys 95% CIs of ±0.33 on individual TPRs. Any gap "improvement"
reported on these datasets is statistically uninterpretable. COMPAS's MDE
is undefined because the smallest eligible group (Native American) has zero
test positives.

For the clinical datasets, this means: Diabetes and SUPPORT2 can detect
gaps ≥ 0.11–0.24 (moderate); only the Folktables datasets (≥ 39k test rows)
can reliably detect gaps in the 0.02 range that the literature routinely
reports.

**Takeaway for deployment:** the MDE should be reported alongside any
fairness gap. A hospital deploying on a 200-patient registry cannot claim
"our model is fair" from a gap of 0.05 — the MDE is 10× larger than the
measurement. The `scripts/small_sample_regime.py` experiment shows CI width
exploding as n shrinks, providing a visual tool for governance committees
to understand when a fairness audit is statistically meaningful.

### Consolidated takeaways

- **Prefer methods that level up.** Clinical-floor constraints and
  opportunity-preserving thresholds raise the disadvantaged group; worst-case
  and aggressive-DRO methods disproportionately level down.
- **Gap magnitude is not enough.** Always read gap change with its *direction*,
  paired-bootstrap CI, and AUPRC/NB cost.
- **Per-dataset validation is mandatory.** No method achieves significant gap
  reduction on all 12 datasets; 38 EOpp-increase cells confirm that aggregate
  results mislead.
- **Fairness improvements are not free.** DCA reveals a 3:1 NB-loss-to-gain
  ratio across method×dataset cells. The rare methods that improve *both*
  fairness and clinical utility are floor-raisers (`postproc_min_npv`,
  `postproc_min_sensitivity_reject_error`).
- **Measure intersectional fairness directly.** Marginal EO methods can worsen
  subgroups; do not infer intersectional fairness from the marginal.
- **Use the transport counterfactual when A is available.** Flip-Δ is blind to
  proxies; Δ_OT is not.
- **Re-tune after shift; deferral is the robust default.** Static thresholds can
  invert off-distribution; Δ-deferral's fairness holds and its coverage flags
  the shift.
- **Report the MDE.** Small datasets (n < 200 test, n_pos < 20 per group)
  cannot support fairness claims. The MDE turns this from a qualitative
  caution into a quantitative statement.

### Clinical interpretation

- **Triage / deferral:** Δ-based policies give hospitals an auditable,
  shift-robust mechanism for documenting when the model is trusted versus when
  human review is required; coverage drift is a monitoring signal, not just a
  metric.
- **Fairness governance:** the paired-bootstrap CI is the instrument for a
  committee to ask "is this gap change real on *our* data?" The Wilcoxon test
  supports the broader question of whether a method family works *in general*.
  MDE tells them whether the audit is even meaningful at their sample size.
- **Clinical utility:** DCA curves provide the honest answer to "does this
  fairness intervention help or hurt patients?" at the deployed decision
  threshold. The 3:1 NB-loss ratio means most interventions carry a real
  clinical cost — governance must weigh this against the fairness gain.
- **Intersectional monitoring:** the gerrymandering result shows marginal
  mitigation is not enough; `sex|race`-style joint attributes must be tracked
  explicitly, which the toolkit now routes into `results.csv`.

Overall: inference-time guardrails — group-threshold postprocessing, clinical
floors, and Δ-based deferral — offer practical, reversible fairness gains for
locked clinical models, provided they are read with paired CIs, direction,
DCA utility cost, MDE, and transfer diagnostics rather than gap magnitude
alone.

---

## Previous results (superseded — retained for comparison)

> **What changed since these findings, and why.** The results below predate the
> current two-config benchmark and several corrections. They are kept verbatim
> in intent so the newer numbers can be compared against them, but they should
> **not** be cited as current. The distinguishing changes:
>
> **Datasets.** The previous runs used the single-config `publication.yaml`
> matrix (9–11 datasets) and reported diabetes results affected by
> repeat-encounter leakage. The current benchmark (a) adds a clean
> single-vs-intersectional split across 12 datasets; (b) fixes the diabetes
> loader to split at the patient level (`patient_nbr`), removing an optimistic
> bias; (c) re-specifies Bank Marketing's sensitive attribute from the
> anonymized age column `V1` (77 values) to a 4-bin `age_group` and binarizes
> its `{1,2}` label; and (d) imputes SUPPORT2's missing `race` values so the
> intersectional product is well-defined. *Motivation:* the previous dataset
> configuration produced leaked, crash-prone, or meaningless-group results on
> exactly the clinical datasets that are the point of the toolkit.
>
> **Methods.** The catalog grew to 64 canonical methods, adding `thresh_dp` /
> `thresh_eopp` (previously missing from the catalog and un-runnable),
> score-repair/projection, multicalibration/multiaccuracy, the transport
> counterfactual, the AIF360 reject-option family, and the `deferral_random`
> null control. Helper/tuning scripts were updated from stale names
> (`postproc_eo_*`, `reject_high_delta`) to the canonical set. *Motivation:*
> the previous method set could not run the group-threshold family and lacked
> the score-repair and null-control comparators needed for honest ablations.
>
> **Methodology.** The current analysis enforces `min_group_n = 30` with NaN
> semantics for undefined per-group rates (the previous COMPAS "DP ≈ 1.0" was a
> tiny-cell artifact, not structural bias); adds the direction-of-gap-closure,
> val→test generalization, deferral-signal ablation, and bootstrap-CI
> diagnostics; routes intersectional metrics into `results.csv` (enabling the
> gerrymandering experiment); and fixes a base-artifact-cache bug that had made
> the Folktables shift experiment report identical metrics for every deploy
> state. *Motivation:* the previous methodology could over-report gaps on tiny
> groups, could not distinguish leveling-up from leveling-down, and could not
> validate distribution-shift transfer.
>
> **General requirements of the update.** To move a "previous" claim into the
> "current" section it must be re-verified on the corrected pipeline with the
> size floor applied, accompanied by bootstrap CIs (no bolding of improvements
> whose CI covers zero), and — for tuned methods — the val→test shrinkage audit.

### (Superseded) Summary of Findings

1. **Inference-time counterfactual averaging provides limited gains.** Across
   Adult, Folktables, German Credit, and Clinical datasets, uniform/empirical
   averaging yields modest demographic parity reductions but rarely improves
   equal opportunity. Learned CF weights help only when the sensitive attribute
   strongly correlates with the score, and even then they are dominated by
   fairness-aware thresholding or deferral.

2. **Constrained CF-DRO exposes actionable trade-offs.** The selection rule
   (bisection toward the largest τ whose validation utility stays within ε of
   baseline, retaining the most-fair feasible candidate) previously reported
   30–60% EO reductions. *(Superseded: the current run confirms the ε guarantee
   holds on test but shows the unconstrained `cf_dro_kl` variant achieves
   gap-zeroing largely by leveling down.)*

3. **Δ-based deferral.** Evaluated against the baseline restricted to the same
   retained subset, the `deferral_random` null control, and
   `deferral_uncertainty` at matched coverage; the cascade reports
   combined-system metrics and the secondary model's A-probe AUROC.
   *(Superseded: current results additionally show deferral's fairness is
   shift-robust and its coverage self-throttles under distribution shift.)*

4. **Fairlearn thresholds remain strong baselines.** Equalized-odds
   post-processing often matches or outperforms more complex CF methods,
   especially on large datasets, but suffers on tiny intersectional groups.
   *(Superseded: current results show these marginal EO methods are the most
   prone to intersectional gerrymandering and transfer worst under shift.)*

5. **The COMPAS "DP gap ≈ 1.0" was a metric artifact, not structural bias.**
   The gap was driven by tiny race cells (Native American n=2, Asian n=4)
   entering an unfloored max−min, compounded by undefined TPRs coerced to 0.
   With NaN semantics and `min_group_n = 30`, baseline COMPAS gaps are large but
   ordinary (EO ≈ 0.43, DP ≈ 0.39) — a hard case, not an impossible one.

### (Superseded) Clinical Interpretation

- **Triage/deferral:** Δ-based cascade policies provide a concrete mechanism for
  hospitals to document when the model is trusted versus when human review is
  required; coverage metrics make this auditable.
- **Fairness governance:** constrained DRO and learned weight searches let
  governance committees set explicit tolerances and show how much fairness
  improves under that budget.
- **Intersectional monitoring:** joint-sensitive attributes (`sex|race`) and
  learned CF weights highlight disparities in rare subgroups without retraining.

Overall, the earlier experiments already suggested that inference-time
guardrails — thresholding, constrained DRO, and Δ-based deferral — offer
practical fairness improvements while keeping locked clinical models in service,
with counterfactual averaging alone rarely sufficient. The current results
sharpen this with the direction, transfer, and intersectional diagnostics.
