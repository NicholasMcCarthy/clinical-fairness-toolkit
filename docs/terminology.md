# Terminology Guide

## Task terminology in version 0.4.0

| Term | Meaning |
|---|---|
| Binary classification | One observed two-class target and a declared positive class |
| Multiclass classification | Three or more outcome classes, joint class probabilities and one joint decision |
| Multi-valued sensitive attribute | More than two audit groups; independent of the number of outcome classes |
| Continuous regression | Predict a numeric outcome in stated units; evaluate errors and calibration on that scale |
| Survival | Predict event timing/probability with observed duration and event/censoring status |
| Right censoring | An event is not observed through the recorded observation time; not permanent event absence |
| IPCW | Inverse probability of censoring weighting; depends on the chosen censoring reference and assumptions |
| Horizon risk | Probability of the declared event by a specified time from a defined origin |
| Rank score | Relative ordering score; not necessarily a probability or hazard ratio |
| Signed residual | Prediction minus observed outcome; positive means overprediction |
| MAE / RMSE | Absolute-error and squared-error summaries, in outcome units |
| Macro / weighted | Equal class weighting versus observed class-frequency weighting |
| Method capability | Whether an implementation is available and tested for a task contract; not clinical validation |
| Baseline audit | Performance/fairness evidence without a fairness intervention |
| Cohort vs task | A source population can support distinct targets; tasks from one cohort are not independent datasets |

The synthetic scenario named `multiclass` historically means a multi-valued
**sensitive attribute**, not a multiclass prediction outcome. Its historical name
is retained for compatibility. Current task semantics are in [task-flows.md](task-flows.md).
The detailed research-method glossary below remains relevant to the optional binary
research catalog; it is not a list of supported interventions for every task.

This glossary covers nearly every concept, metric, method, parameter, and
output column used throughout the `cft` project, so readers can interpret
experiments, plots, `results.csv`, and the methodology consistently. It is
organized into thematic sections; within each, terms progress from foundational
to specific.

Cross-references: [methodology.md](methodology.md) for formulas and selection
rules, [results_discussion.md](results_discussion.md) for findings, and
[experiments.md](experiments.md) for the supplementary experiments.

---

## 1. Core framing

### Inference-time mitigation
Any operation applied **after** a model is trained, without modifying weights or
retraining. Examples: threshold adjustments, counterfactual averaging, deferral
policies, randomized post-processing, score repair. Contrasts with
training-time mitigations (reweighting, regularization, adversarial debiasing).
The premise is a *locked* model — regulatory constraints, proprietary systems,
or compute limits prevent retraining.

### Training-time mitigation
A method that changes the fitted model, e.g. sample reweighting. Included in the
benchmark only as a reference point (how much a *retrained* model would gain);
never the headline, because it violates the locked-model premise.

### Base model / base classifier
The fixed, pre-trained scorer `f`. In this repo it is always `logreg`
(scikit-learn `LogisticRegression`) or `hgb` (`HistGradientBoostingClassifier`).
No deep learning: model capacity is held ordinary and constant on purpose.

### Sensitive attribute \(A\)
The protected characteristic (sex, race, age band, etc.) with respect to which
fairness is evaluated. May be binary, multi-valued, or an intersectional
product. Denoted `A` in code (`A_train`, `A_val`, `A_test`).

### Group
A distinct value of the sensitive attribute (e.g. `Female`, `Male`), or of an
intersectional combination (e.g. `Female|Black`). Metrics are computed per group
and compared across groups.

### Advantaged / disadvantaged group
Defined by baseline outcome rate: the group with the highest baseline TPR (or
positive rate) is *advantaged*; the lowest, *disadvantaged*. Used by the
direction-of-gap-closure analysis to decide whether a mitigation levelled up or
down.

---

## 2. Counterfactual concepts

### Counterfactual prediction \(f(x,a)\)
Model score obtained by holding all non-sensitive features \(x\) fixed while
swapping in a particular sensitive attribute value \(a\). Enables measuring how
predictions change across demographic groups without retraining. The full grid
\(\{f(x,a)\}_a\) is the object all CF methods manipulate.

### Counterfactual averaging
Replace the original score with a weighted combination of counterfactual scores
\(f(x,a)\).
- **Uniform averaging:** equal weight for each sensitive value.
- **Empirical averaging:** weight by global \(P(A)\).
- **Conditional averaging:** weight by \(\hat P(A\mid X)\) (see below). Creates a
  continuum between baseline (if \(\hat P\) is one-hot) and uniform.
- **Learned averaging:** weights fit to optimize a fairness/utility objective.

### Conditional weighting \(\hat P(A\mid X)\)
Probabilities from an auxiliary "A-probe" classifier predicting the sensitive
attribute from non-sensitive features. Used to weight counterfactual scores
(conditional averaging) or to adapt DRO uncertainty sets. A **temperature** \(T\)
smooths it toward uniform.

### Counterfactual swap (`cf_swap`)
Replace every instance's score with its counterfactual under a single reference
group (usually the majority) — i.e. "score everyone as if they were the
reference group." The most aggressive CF replacement.

### Δ (delta) / counterfactual sensitivity
\(\Delta(x) = \max_a f(x,a) - \min_a f(x,a)\). Measures how much a prediction
depends on the sensitive attribute. High Δ indicates strong reliance on \(A\).
Logged per example, summarized as `test_cf_sensitivity_mean` /
`test_cf_sensitivity_median`.

### Flip-Δ vs Δ_OT (transport sensitivity)
Flip-Δ (the `Δ` above) is **direct-path sensitivity**: it varies A while
freezing all other features, so it is blind to dependence mediated by proxies (a
model that ignores its A input but scores on an A-correlated feature has
flip-Δ ≡ 0). \(\Delta_{OT}(x)\) compares \(f(x, a_{obs})\) against
\(f(T_{a\to a'}(x), a')\), where \(T\) is a per-feature quantile transport map
fitted on training data (FlipTest; Black et al. 2020) — proxy features move
*with* the attribute. Neither dominates: flip-Δ misses proxy-mediated
dependence; Δ_OT can "explain away" direct effects that align with
distributional shifts. Report both, alongside the A-probe AUROC (the visibility
bound on flip-based methods). Logged as `test_method_delta_ot_val_mean` /
`test_method_delta_ot_test_mean`.

### Transport map \(T_{a\to a'}\)
A per-feature quantile mapping that transports feature values from the source
group's distribution to the target group's, fitted on training data. Underlies
`cf_transport` and Δ_OT. `frozen_features` are excluded from transport when
domain knowledge marks them as non-descendants of A (e.g. age).

### A-probe (proxy leakage indicator)
Auxiliary classifier trained to predict \(A\) from \(X\) (excluding \(A\)). High
probe AUROC (`a_probe` in `metrics.json`) means the sensitive attribute is
predictable from features — proxies are present, so flip-based methods
under-report true dependence, while conditional/transport methods gain traction.

---

## 3. Robust and constrained aggregation

### Distributionally robust optimization (DRO) over \(A\)
Soft-min of counterfactual scores by solving:
\[\hat p(x) = \min_{q \in \mathcal U(p)} \sum_a q(a) f(x,a)\]
where \(\mathcal U(p)\) is a KL-divergence ball. Interpolates between averaging
(\(\tau \to 0\)) and worst-case min (large \(\tau\)). `cf_dro_kl` is the
unconstrained soft-min.

### Worst-case minimum (`cf_worstcase_min`)
The limiting case \(\hat p(x) = \min_a f(x,a)\): score everyone by their least
favourable counterfactual. Maximally conservative; strongly prone to levelling
down.

### Constrained DRO (AUROC tolerance \(\epsilon\))
Variants of DRO that restrict AUROC degradation on a validation split. A
candidate \(\tau\) is accepted only if its AUROC is within an absolute drop of
\(\epsilon\) from the baseline, and the method selects the most fair candidate
(e.g., smallest EO gap) among those. `cf_dro_kl_constrained`; the selected value
is logged as `test_method_tau_selected`.

### Notation convention
Used throughout code and docs: \(\tau\) = KL-DRO robustness parameter (`tau`);
\(T\) = conditional-averaging temperature (`temperature`); \(\tau_\Delta\) =
deferral threshold (`delta_threshold`); \(\epsilon\) = AUROC tolerance
(`epsilon`); \(\lambda\) = OT repair amount (`repair_amount`).

---

## 4. Post-processing families

### Threshold post-processing
Choosing per-group decision thresholds to satisfy a fairness criterion (DP,
EOpp, EOdds) rather than a single global threshold. The classic, cheap, strong
default; requires observed A at deployment. Generic dispatchers `postproc_dp`,
`postproc_eopp`, `postproc_eodds` reach concrete variants via a `solver` param.

### Randomized post-processing
Fairness constraints enforced by assigning acceptance probabilities rather than
deterministic thresholds:
- **Fairlearn ThresholdOptimizer:** standard randomized-threshold baseline for
  equalized odds/demographic parity.
- **In-house DP randomization:** target global positive rate per group with
  randomized ties.

### Slack variants
`*_slack` / `*_slack_opt`: allow a bounded fairness violation (`slack`) rather
than exact parity, trading a small residual gap for higher utility;
`_opt` searches for the utility-optimal point within the slack band.

### Reject-error hybrids
`*_reject_error` / `*_reject_error_opt`: combine fairness thresholds with an
error-based deferral, fitting the fairness thresholds on the *retained*
(non-deferred) validation subset. `_opt` additionally optimizes the operating
point.

### Clinical floor constraints
Threshold rules that guarantee a minimum per-group clinical operating metric:
`postproc_min_sensitivity` (min TPR), `postproc_min_specificity` (min TNR),
`postproc_min_ppv`, `postproc_min_npv`. These preferentially *level up* the
disadvantaged group and are the most clinically defensible fairness constraints.

### Cost-sensitive threshold (`postproc_cost_sensitive`)
Threshold set by asymmetric false-negative/false-positive costs (`fn_cost`,
`fp_cost`) rather than a fairness gap directly — the decision-theoretic route to
group operating points.

### Delta-aware threshold (`thresh_delta_aware`)
Per-instance threshold adjustment using \(\Delta(x)\): shift the bar for
instances whose score depends strongly on A.

### Score repair methods
- **`postproc_recalibrate_group`**: per-group Platt/isotonic recalibration
  (sufficiency-first baseline). `calibrator` chooses the method.
- **`postproc_ot_repair`**: Wasserstein-barycenter quantile repair of group
  score distributions; `repair_amount` \(\lambda \in [0,1]\) traces the DP–utility
  geodesic; rank-preserving within groups; destroys group calibration by
  construction (compose with `recalibrate: group` to watch the impossibility
  trade-off).
- **`postproc_score_projection`**: exact KL information projection onto
  group-mean parity via per-group logit tilts (`criterion: dp|eopp`, `tol`
  band); the closed-form special case of FST / FairProjection. The applied
  tilts are logged (`test_method_tilts`).
- **`postproc_fst` / `postproc_fairprojection`**: thin wrappers around the
  reference implementations of Optimized Score Transformation (Wei et al. 2020)
  and FairProjection (Alghamdi et al. 2022); fall back to `score_projection`
  when the packages are absent (recorded in `fst_impl` / `fairproj_impl`).

### Multicalibration / multiaccuracy
- **`postproc_multicalib`** (Hébert-Johnson et al. 2018): iterative additive
  patches over (group × score-bin) cells until every cell's residual mean is ≤
  `alpha`; patches require passing a standard-error significance guard
  (`z_guard`) to avoid chasing sampling noise in small cells; the fitted
  artifact is an ordered, inspectable (edges, cell→offset) list replayed on test.
  `bins`, `min_cell_n`, `max_iters` control resolution.
- **`postproc_multiaccuracy`** (Kim et al. 2019): boosting-style logit updates
  against an auditor (`auditor: tree|linear`) regressed on residuals; `features:
  x` yields a deployed corrector that never reads observed A, `x_plus_a` uses A;
  step size `eta`, stop tolerance `alpha`.

---

## 5. Deferral / reject-option

### Δ-based deferral (`deferral_delta`)
Inference policy that **abstains** when \(\Delta(x)\) exceeds a threshold.
Reports coverage (fraction of kept predictions) and runs fairness/utility
metrics on the retained subset. `signal: flip` (no observed A needed) or
`transport` (Δ_OT; needs A). Lower coverage → typically lower unfairness.

### Error-risk deferral (`deferral_error_risk`)
Abstains on instances with high estimated error risk; `risk_mode: balanced`
(overall error) or `fp` (precision-first / false-positive averse).

### Uncertainty deferral (`deferral_uncertainty`)
Abstains on low-confidence predictions; `signal: margin` (distance from
threshold) or `entropy`.

### Random deferral (`deferral_random`)
The **null control**: abstains at random at a matched coverage. Any fairness
gain reproduced by `deferral_random` is a coverage artifact, not a property of
the deferral signal — the mandatory comparator in the deferral ablation.

### Cascade deferral coverage
For `deferral_delta` with `mode: cascade`, the system records how many cases are
handled by the primary model (with sensitive attribute) versus a secondary model
(trained without the sensitive attribute). There is no full abstention; the
coverage split shows how often each expert is used. Honest carve-out: the
secondary model is a *new trained component* (a change-control event), and
training it without A does not make it attribute-independent under proxy leakage
— report its A-probe AUC.

### Coverage
Fraction of cases the automated system handles (does not defer). `test_coverage`;
`test_n_deferred`, `test_n_retained`, `test_n_total` give the counts.

### Per-group deferral rates
`test_defer_rate_group__<g>` (plus `test_defer_rate_gap`, and the
positive/negative-label splits `defer_rate_pos_gap` / `defer_rate_neg_gap`):
selective prediction can magnify disparities (Jones et al. 2021), so coverage
parity is a first-class fairness metric for deferral methods.

### Deferred-subset metrics (`test_deferred_*`)
All standard metrics recomputed on the **deferred** (abstained) subset — the
mirror of the retained metrics — so reviewers can see who is being sent to human
review and whether that subset is itself skewed.

---

## 6. Fairness metrics

### Demographic parity (DP) gap
`test_dp_gap`: max−min across groups of the positive-prediction rate
\(P(\hat y = 1 \mid A=a)\). Zero = equal selection rates.

### Equal opportunity (EOpp) gap
`test_eopp_gap`: max−min across groups of the true-positive rate
\(P(\hat y = 1 \mid y = 1, A=a)\). Zero = equal recall for the deserving.

### Equalized odds (EOdds) gap
`test_eodds_gap`: the larger of the TPR gap and the FPR gap across groups. The
strictest of the three parity criteria.

### Precision / recall / specificity gaps
`test_precision_gap`, `test_recall_gap`, `test_specificity_gap`: max−min across
groups of PPV, TPR, and TNR respectively.

### Worst-group metrics
`test_worst_group_accuracy`, `test_worst_group_brier`, `test_worst_group_ece`:
the least favourable group's value. Complements gaps: a small gap with a bad
worst-group value is still bad.

### Direction of gap closure
Post-hoc classification of *how* a gap changed vs the matched baseline:
- **leveling_up:** disadvantaged group's TPR rises more than advantaged's
  (desirable).
- **leveling_down:** advantaged group's TPR falls toward the disadvantaged
  (in clinical settings, withholding care).
- **mixed / reordered / widened / unchanged / undetermined:** other cases.
Operationalizes the Mittelstadt-Wachter-Russell (2023) levelling-down critique.

### min_group_n (gap size floor)
`metrics.min_group_n` excludes groups below a sample-size floor from gap and
worst-group aggregates (they remain fully reported in `per_group` with
`included_in_gaps: false`; `test_n_groups_excluded` counts them,
`test_n_groups` counts those retained). Undefined per-group rates (empty
denominators, e.g. TPR with no positives) are NaN and never enter gaps. Without
the floor, n<30 cells can drive max−min gaps to ≈1.0 (the historical COMPAS
DP≈1.0 artifact). Benchmark configs default to 30.

---

## 7. Multi-attribute and intersectional fairness

### Multi-attribute fairness
Handling multiple sensitive attributes (sex, race, etc.):
- **Secondary sensitive metrics:** fairness reported for each attribute
  individually (`metrics.secondary_sensitive`).
- **Intersectional metrics:** treat combinations (sex×race) as groups to avoid
  fairness gerrymandering (`metrics.intersectional`), flattened into
  `test_intersect__<attr>__<metric>` columns.
- **Sensitive combo:** configuration (`features.sensitive_combo`) forming a
  joint sensitive attribute (e.g. `sex|race`) as the primary group for CF
  methods and threshold rules.

### Fairness gerrymandering
Mitigating a disparity on one *marginal* attribute while leaving — or worsening
— the disparity on an *intersection* (Kearns et al. 2018). Measured by the
marginal-vs-intersectional experiment via `interference = Δintersectional −
Δmarginal`; positive interference with an improved marginal is the signature.

### Single vs intersectional benchmark configs
`tuned_benchmark_single.yaml` runs each dataset's default single attribute;
`tuned_benchmark_intersectional.yaml` runs the `sensitive_combo` product. Kept
separate because intersectional cells are smaller, more numerous, and
incompatible with binary-only methods.

---

## 8. Utility, clinical, and calibration metrics

### AUROC / AUPRC
`test_auroc` (area under ROC), `test_auprc` (area under precision-recall). AUPRC
is more informative under class imbalance.

### Accuracy / balanced accuracy
`test_accuracy`; `test_balanced_accuracy` = mean of per-class recall, robust to
imbalance.

### Clinical rates
`test_precision` (PPV), `test_recall` (sensitivity / TPR), `test_specificity`
(TNR), `test_npv`, `test_f1`, `test_pos_rate` (predicted positive rate).

### Brier score
`test_brier`: mean squared error between predicted probability and actual label.
A proper scoring rule combining calibration and discrimination.

### ECE (expected calibration error)
`test_ece_10`: average gap between predicted probability and empirical outcome
over 10 bins. Group-wise variants per sensitive group.

### Calibration slope / intercept (per group)
Logistic recalibration (Cox): fit \(y \sim a + b\,\mathrm{logit}(p)\) within each
group. Slope \(b<1\): scores too extreme; \(b>1\): too moderate; intercept
\(a \ne 0\): systematic over/under-estimation. More informative than binned ECE
in small groups (Van Calster et al. 2019). Summaries: `worst_group_ece`,
`worst_group_brier`, `group_ece_gap`, `worst_calib_slope_dev`; per-group columns
`test_group__<g>__{ece,brier,calib_slope,calib_intercept}`.

### Net benefit / decision curve
`test_net_benefit` (and `test_net_benefit_treat_all`): decision-curve analysis
(Vickers & Elkin 2006). Net benefit weighs true positives against false
positives at the decision threshold's implied cost ratio; `treat_all` is the
baseline of treating everyone. Ties model scores to clinical utility rather than
pure discrimination.

### Tail metrics (`test_tail_top_10pct_*`)
All metrics recomputed on the top-10%-by-score subset — the high-risk tail where
clinical decisions concentrate. Reveals whether fairness/utility holds where it
matters most, not just on average.

### Collapse flags (fairness-by-trivialization)
`test_collapsed` and its components (`collapse_all_positive`,
`collapse_all_negative`, `collapse_low_f1`, `collapse_low_recall`,
`collapse_low_specificity`): detect degenerate operating points where a method
achieves a "fair" gap by predicting a constant or near-constant label. A gap of
zero with a collapse flag set is not a fairness success.

### Decision threshold / threshold strategy
The probability cutoff converting scores to decisions. `threshold.strategy`:
`youden` (maximize TPR−FPR on validation, the default), `f1` (maximize F1), or
`fixed` (a supplied `value`). Logged as `threshold` and
`test_method_decision_threshold`.

---

## 9. Attribute-availability taxonomy

### mitigation_requires_A / deploy_requires_A
Per-run taxonomy flags in `results.csv`.
- **`mitigation_requires_A`**: the mitigation layer itself reads the observed
  sensitive attribute per patient at prediction time (group thresholds,
  group-wise score transforms, transport, multicalib; multiaccuracy only with
  `features: x_plus_a`; Δ-deferral only with `signal: transport`).
- **`deploy_requires_A`**: the combined requirement including the base model's
  input. CF-replacement methods (averaging, swap, DRO, worst-case) are A-free at
  deployment even when the model has an A input slot, because they feed synthetic
  values. Slice the frontier on `deploy_requires_A == False` for the
  no-attribute-conditioning analysis.

### Disparate treatment
Using the sensitive attribute directly in a decision. Methods that require A at
deployment may raise disparate-treatment concerns even while reducing disparate
*impact*; the taxonomy flags make this explicit for governance review.

---

## 10. Experiments and diagnostics

### Pareto frontier / tradeoff curve
Plot of a fairness metric (e.g., DP gap) versus utility (AUROC) as one method
parameter varies (temperature, DRO radius, coverage, repair amount). Highlights
the best achievable tradeoffs for inference-time methods.

### Δ distribution plots
Histogram/density of per-example \(\Delta(x)\). Heavy right tail → many
individuals strongly affected by \(A\); Δ shrinkage after mitigation → reduced
dependence on \(A\).

### Coverage curves
For deferral/reject methods, coverage vs fairness (or coverage vs AUROC) curves
show how abstaining on high-Δ points trades utility for fairness.

### Proxy-strength visibility experiment
Synthetic sweep (`proxy_sweep` scenario, `proxy_strength ∈ [0,1]`) holding A's
total label effect fixed while routing it from a direct channel to a proxy
feature. Demonstrates flip-Δ collapsing to 0 while Δ_OT stays elevated as
proxy strength rises — the empirical case for the transport counterfactual.

### Validation→test generalization audit (winner's curse)
For validation-tuned methods (`cf_dro_kl_constrained`, learned `cf_avg`),
reports whether the ε utility constraint still holds on test and the
**shrinkage** = test improvement / validation improvement (1.0 = fully
generalizes, <0 = reversed). Guards against selecting on a noisy validation gap.

### Distribution-shift protocol (Folktables)
Train and tune on a *fit* state/year, evaluate the frozen method on *deploy*
states/years by assembling a split whose train/val come from fit and test from
deploy. Tests whether tuned utility guarantees and fairness improvements
transfer off-distribution.

---

## 11. Datasets and scenarios

### Clinical-style datasets
UCI Diabetes 130-US (hospital readmission), UCI Heart Failure (mortality),
SUPPORT2 (in-hospital mortality). The target application; subgroups are
clinically meaningful strata (gender×race, sex×smoking). Diabetes uses
patient-level splitting (`patient_nbr`) to prevent repeat-encounter leakage.

### Classic fairness benchmarks
Adult, COMPAS, Folktables ACS (Income/Employment/Health-Insurance), German
Credit, Fairlearn Bank Marketing / Credit Card — for comparability with the
literature and scale stress-tests.

### Synthetic scenarios
Generated datasets with a *known* causal role for A, used to validate CF
behavior:
- **spurious:** A non-causal → CF methods should help fairness.
- **causal:** A causal → CF methods should harm utility.
- **proxy / proxy_sweep:** A routed through observable features (proxy_sweep
  adds the `proxy_strength` knob for the visibility experiment).
- **interaction:** heterogeneous group effects.
- **balanced / imbalanced:** equal vs skewed class/group rates.
- **structural_bias:** label bias correlated with group.
- **multiclass:** multi-valued sensitive attribute.

---

## 12. Output columns and metadata

### run_id / config fingerprint
Unique per-run identifier and the timestamp-free `config_fingerprint` used by
`--skip-existing` to resume interrupted benchmarks.

### method_family
Coarse grouping of methods (`baseline`, `train_time`, `postproc`, `cf`,
`deferral`, `fairlearn`, `aif360`) used for aggregated analysis and plot styling.

### method_params
JSON-serialized dict of the method's parameters, echoed for reproducibility.

### Method metadata columns (`test_method_*`)
Every run records the hyperparameters and derived quantities used, e.g.
`test_method_temperature`, `test_method_tau` / `test_method_tau_selected`,
`test_method_epsilon`, `test_method_coverage` / `coverage_effective`,
`test_method_target_rate`, `test_method_weights` / `weight_source`,
`test_method_use_logits`, `test_method_repair_amount`, `test_method_solver`,
`test_method_slack`, `test_method_criterion`, `test_method_tilts`,
`test_method_bins` / `alpha` / `z_guard` / `min_cell_n` (multicalib),
`test_method_auditor` / `eta` / `features` (multiaccuracy),
`test_method_frozen_features` / `n_transported_features` (transport),
`test_method_fn_cost` / `fp_cost` (cost-sensitive),
`test_method_min_tpr` / `min_tnr` / `min_ppv` / `min_npv` (clinical floors),
`test_method_signal` / `mode` / `risk_mode` (deferral),
`test_method_feasible_all` / `feasible_groups` / `skipped_degenerate` (guards),
and `test_method_fst_impl` / `fairproj_impl` / `objective_impl` (which reference
implementation ran). These enable filtered analysis and tradeoff curves.

### Randomized DP target rate
`test_method_target_rate`: the proportion of positives per group when enforcing
demographic parity randomly.

### Degenerate-group guard
`test_method_skipped_degenerate` lists intersectional groups too small or
label-degenerate to fit (all one class on validation); such methods fall back to
baseline predictions with a warning rather than crashing. `feasible_groups` /
`feasible_all` report which groups a constraint could actually be satisfied on.

### Output files per run
```
outputs/runs/<run_id>/
  config.json     # full config snapshot
  metrics.json    # val + test metrics (nested test/val + taxonomy flags)
  preds.parquet   # per-sample: split, y, p, yhat, A (+ p_a=<v>, delta for CF; deferred for deferral)
```
Global summary: `outputs/results.csv` (flat test metrics + `method_family` +
`method_params`). Aggregated across seeds: `outputs/results_agg.csv`
(mean/std/CI95).

---

## 13. Reproducibility and infrastructure

### Base-artifact cache
In-process LRU memoization of the method-independent work (dataset load,
preprocessing, model fit, base predictions, CF grid) keyed by the base config.
Every method sharing a (dataset, model, seed, feature-config, threshold) reuses
one base model. Disable with `CFT_DISABLE_BASE_CACHE=1`; size via
`CFT_BASE_CACHE_SIZE`. Results are identical either way — it is pure
memoization. (Note: experiments that inject data behind an identical config,
like the Folktables shift, must clear the cache per split.)

### Paired stratified bootstrap
`scripts/compute_statistics.py`: the **headline CI** for all method-vs-baseline
claims. Resamples per-sample predictions stratified by group (group sizes held
fixed), computes the *difference* (method − baseline) for each gap metric and
net benefit, and reports the 2.5th/97.5th percentile interval on the delta.
Because both method and baseline are evaluated on the same resampled rows
(paired), this is strictly more powerful than comparing two separate CIs.
A delta CI that excludes zero supports the claim that the method differs from
baseline on that metric.

### Jeffreys Beta-Binomial interval
Bayesian credible interval for a per-group proportion (TPR, FPR, selection rate)
using the Jeffreys Beta(0.5, 0.5) prior — the standard uninformative reference
prior for binomial proportions. Produces honest intervals at small n and avoids
the Wald interval's known under-coverage near 0 or 1. Used in
`scripts/compute_statistics.py` for per-group rate reporting.

### Wilcoxon signed-rank + BH-FDR
Family-level test: "does this method reduce the gap *in general* across
datasets?" Wilcoxon signed-rank on per-dataset mean gap deltas (method −
baseline), with Benjamini-Hochberg False Discovery Rate correction within each
metric. Suitable for the abstract-level claim; per-cell bootstrap is the
dataset-specific claim.

### Minimum detectable effect (MDE)
The smallest TPR gap that could be reliably detected (80% power, α=0.05) given
the per-group positive counts of the two smallest groups. Computed per
(dataset, model, seed) from the baseline confusion matrix. Quantifies which
datasets can support fairness claims: HF (MDE ≈ 0.40) cannot distinguish a
real gap from noise; adult (MDE ≈ 0.02) can.

### Decision Curve Analysis (DCA)
Net benefit plotted across a range of threshold probabilities
(pt ∈ [0.01, 0.50]), with treat-all and treat-none comparators. The clinically
principled utility metric: it weighs true positives against false positives at
the threshold's implied harm ratio, connecting model scores to clinical
decision-making rather than pure discrimination. Computed post-hoc from
saved predictions by `scripts/compute_statistics.py`; plotted by
`scripts/pub/plot_dca.py`.

### Seed aggregation
Three seeds (42, 1337, 9001) support across-seed aggregation (mean/std) in
`results_agg.csv`. The seed-level interval uses the t-distribution (df=n−1)
with sample std (ddof=1), correctly wider than the old z=1.96 approximation.
This is a **secondary robustness check** (evidence that results hold across
splits), not the headline CI — the paired bootstrap carries inference.

### Utility metric hierarchy
1. **AUPRC** (primary discrimination, default table sort): robust to class
   imbalance.
2. **Net benefit / DCA** (primary clinical utility): ties scores to decisions.
3. **Calibration** (Brier + group slope/intercept): deployment readiness.
4. **AUROC** (supplementary): discrimination sanity check only; demoted because
   it is threshold-independent and prevalence-insensitive.

### Kleinberg-Chouldechova impossibility
DP, EOdds, and calibration cannot be simultaneously satisfied when base rates
differ across groups. EOdds and DP are also mutually incompatible in general.
The three fairness criteria (DP, EOpp, EOdds) are therefore reported as
*alternative operating criteria*, not a scoreboard.

---

Use this glossary when interpreting `results.csv`, the aggregated summaries, and
the plots under `outputs/plots/**`. For clinical datasets, terms like
"coverage", "deferral", and "intersectional group" carry the same meaning but
the subgroups correspond to clinically meaningful strata (e.g. gender×race,
sex×smoking).
