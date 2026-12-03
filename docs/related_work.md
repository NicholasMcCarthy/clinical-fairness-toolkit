# Related Work

## Clinical toolkit references for 0.4.0

The current contribution is a task-aware audit/evidence workflow. The primary
references are [TRIPOD+AI](https://doi.org/10.1136/bmj-2023-078378) for reporting,
[Fairlearn](https://jmlr.org/papers/v24/23-0389.html) and
[AI Fairness 360](https://arxiv.org/abs/1810.01943) for the broader fairness ecosystem,
[scikit-learn](https://jmlr.org/papers/v12/pedregosa11a.html) for tabular estimators,
[scikit-survival](https://jmlr.org/papers/v21/20-729.html) and
[lifelines](https://doi.org/10.21105/joss.01317) for censored-outcome modelling.

[Fair Regression](https://proceedings.mlr.press/v97/agarwal19d.html) distinguishes
continuous-outcome objectives from binary error-rate parity. An objective in the
literature is not automatically a validated postprocessor in CFT. Nonbinary flows
retain baseline defaults and offer [explicit native implementations](native-postprocessing.md)
with pinned author-code references and documented adaptations. The
[survival intervention review](survival-intervention-literature.md) gives the
censoring-aware background; its dated implementation assessment predates 0.4.0.

The [nonbinary post-hoc reading list](nonbinary-posthoc-literature.md) compares
multiclass LP/projection methods, regression transport and interval methods,
and survival calibration/decision approaches. The
[dataset-only audit proposal](dataset-only-audit-proposal.md) distinguishes
descriptive cohort evidence from predictive fairness. Dataset-only mode remains
proposed; the native implementation guide identifies the now-implemented methods.

The detailed references below support the retained binary research catalog and
historical experiments; they do not imply that every method is enabled for every
task. See [task flows](task-flows.md) for current capability boundaries.

The approach taken here sits at the intersection of several lines of fairness
research:

1. **Threshold-based post-processing** (Hardt et al., 2016): adjust per-group
   decision thresholds to satisfy equalized odds or equal opportunity. Our
   Fairlearn integrations and in-house DP randomization follow this tradition,
   extending it with intersectional metrics and robust logging for clinical
   contexts.

2. **Counterfactual fairness** (Kusner et al., 2017) and subsequent work on
   counterfactual adjustments: rather than retraining the model, compute
   predictions for each sensitive attribute value and combine them. Prior work
   largely assumed access to structural causal models; we apply lightweight
   versions (uniform/empirical/conditional averaging, worst-case, DRO) suitable
   for tabular clinical data.

3. **Distributionally robust optimization** (Ben-Tal & Nemirovski; Duchi et al.;
   Sinha et al.): optimize for worst-case group shifts. Our KL-DRO and
   constrained variants use this machinery to expose the fairness–utility
   frontier under explicit AUROC tolerances.

4. **Selective prediction / reject option** (Chow, 1970; Geifman & El-Yaniv,
   2017): abstain on cases where the model is unreliable. We adapt this idea to
   fairness by using counterfactual sensitivity Δ(x) as the abstention signal
   and by introducing cascades that defer high-Δ cases to a secondary model
   trained without sensitive attributes.

5. **Intersectional fairness** (Kearns et al., 2018; Hébert-Johnson et al.,
   2018): monitor exponentially many subgroups to avoid fairness gerrymandering.
   Our benchmark supports joint-sensitive attributes (e.g., `sex|race`) and
   intersectional metrics across all inference-time methods.

6. **Transport-based counterfactual testing** (Black, Yeom & Fredrikson,
   2020, "FlipTest"; lineage: Feldman et al., 2015): generate counterfactual
   inputs by optimal transport between group-conditional feature
   distributions rather than by attribute flips with frozen covariates. Our
   `cf_transport` / Δ_OT implements the per-feature quantile (comonotone)
   approximation; our flip-based methods are its zero-transport special
   case. Path-specific and causal treatments (Kusner et al., 2017; Nabi &
   Shpitser, 2018; Chiappa, 2019; bounds: Wu et al., 2019) are discussed as
   the unidentified ideal.

7. **Multicalibration and multiaccuracy** (Hébert-Johnson, Kim, Reingold &
   Rothblum, 2018; Kim, Ghorbani & Zou, 2019): post-hoc calibration
   guarantees over many (small, overlapping) subgroups — the principled
   answer to the rare-intersection regime that motivates this framework,
   implemented here with a standard-error patching guard.

8. **Optimal-transport score repair** (Feldman et al., 2015; Gordaliza et
   al., 2019; Jiang et al., 2020; Chzhen et al., 2020): transport
   group-conditional score distributions to a common (barycenter) target;
   for one-dimensional scores this reduces to quantile matching with a
   partial-repair interpolation.

9. **Information-theoretic score projection** (Wei, Ramamurthy & Calmon,
   2020, FST; Alghamdi et al., 2022, FairProjection): minimal-divergence
   transformation of scores onto fairness-constrained sets. We implement
   the exact closed-form special case for binary scores under group-mean
   constraints (per-group exponential tilts); the full methods are
   integration targets from the authors' reference code.

10. **Reject-option classification** (Kamiran, Karim & Zhang, 2012) — the
    backend of our `aif360_dp/eopp/eodds` and `aif360_reject_option`
    baselines — and fairness-aware abstention theory (Schreuder & Chzhen,
    2021). Jones et al. (2021) show selective classification can *magnify*
    group disparities, which motivates our per-group coverage reporting
    and the random-deferral null control. Mittelstadt, Wachter & Russell
    (2023) supply the "leveling down" critique relevant to worst-case
    aggregation methods.

While each individual technique has appeared before, our contribution lies in
systematically evaluating them in a clinical-style setting with locked models,
joint-sensitive attributes, explicit AUROC constraints, and deployable
artifacts suitable for regulatory review.
