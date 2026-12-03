from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import streamlit as st

from cft.demo.catalog import ALL_UI_METHODS, METHOD_REFERENCES, METRIC_DESCRIPTIONS


ROOT = Path(__file__).resolve().parents[4]
README_PATH = ROOT / "README.md"
PARETO_PATH = ROOT / "outputs" / "pub" / "tables" / "pareto_table.tex"


def _render_sidebar() -> None:
    if hasattr(st.sidebar, "page_link"):
        st.sidebar.page_link("app.py", label="Fairness Adjustment Lab", icon="⚖️")
        st.sidebar.page_link("pages/About_and_Guide.py", label="About and Guide", icon="ℹ️")
        st.sidebar.page_link("pages/Glossary.py", label="Glossary", icon="📚")
    else:
        st.sidebar.markdown("- ⚖️ Fairness Adjustment Lab")
        st.sidebar.markdown("- ℹ️ About and Guide")
        st.sidebar.markdown("- 📚 Glossary")


def main() -> None:
    st.set_page_config(page_title="About Fairness Adjustment Lab", page_icon="ℹ️", layout="wide")
    _render_sidebar()
    st.title("About Fairness Adjustment Lab")
    st.caption("A practical guide for clinicians, researchers, regulators, and ML engineers.")

    tabs = st.tabs(
        [
            "Overview",
            "Clinical Examples",
            "Guidelines",
            "Method Wiki",
            "Metric Wiki",
            "Local Benchmark Notes",
        ]
    )

    with tabs[0]:
        _overview_tab()
    with tabs[1]:
        _clinical_examples_tab()
    with tabs[2]:
        _guidelines_tab()
    with tabs[3]:
        _method_wiki_tab()
    with tabs[4]:
        _metric_wiki_tab()
    with tabs[5]:
        _benchmark_notes_tab()


def _overview_tab() -> None:
    st.subheader("What this app is for")
    st.markdown(
        """
This app helps you answer one deployment-time question:

> If you cannot or should not retrain the model, can you still improve fairness at inference time?

The project is intentionally **tabular-first**, **seeded/reproducible**, and **audit-friendly**:
- methods are mostly post-hoc or inference-time transformations;
- every run is logged with config + metrics + predictions;
- you can compare utility, clinical, and fairness trade-offs in one place.
        """
    )

    st.subheader("Where this comes from")
    readme_excerpt = _extract_readme_excerpt()
    if readme_excerpt:
        st.markdown(readme_excerpt)
    else:
        st.info("README excerpt unavailable; see repository README for full framing.")

    st.subheader("Core idea in plain language")
    st.markdown(
        """
- You already have a model score `p = f(x, a)`.
- Instead of retraining, you either adjust thresholds or transform the score.
- Counterfactual methods ask: *what would the score be if only the sensitive attribute changed?*
- Then they combine those counterfactual scores (average, min, robust soft-min, etc.).

This does **not** guarantee causal fairness; it gives you a practical, inspectable mitigation toolkit.
        """
    )


def _clinical_examples_tab() -> None:
    st.subheader("Clinical scenario playbook")
    st.markdown(
        """
Use these as concrete templates. They are intentionally practical, not academic toy cases.
        """
    )

    scenarios = [
        (
            "Rule-out triage (high sensitivity target)",
            [
                "Goal: miss as few true cases as possible (minimize FN).",
                "Typical methods: `postproc_min_sensitivity`, `postproc_cost_sensitive` with high `fn_cost`, maybe `thresh_eopp`.",
                "Watch: precision drops and workload inflation from extra false positives.",
                "Good dashboard focus: Recall, NPV, EOpp gap, coverage (if using deferral).",
            ],
        ),
        (
            "Rule-in testing (high PPV target)",
            [
                "Goal: positive prediction should be very trustworthy.",
                "Typical methods: `postproc_cost_sensitive` with FP-aware settings, `reject_high_fp_risk` deferral.",
                "Watch: sensitivity can fall; some true positives may be delayed or deferred.",
                "Good dashboard focus: Precision/PPV, FPR, subgroup PPV gap, deferred fraction.",
            ],
        ),
        (
            "Rare disease screening", [
                "Class imbalance is severe: AUROC can look stable while PPV collapses.",
                "Prefer AUPRC, PPV/NPV, and subgroup-level calibration checks.",
                "Try: threshold/postproc methods first, then deferral strategies for uncertain cases.",
                "Counterfactual averaging can help parity, but validate utility carefully.",
            ]),
        (
            "High cost of false negatives (oncology / sepsis escalation)",
            [
                "Use cost-sensitive thresholding with explicit clinical cost ratios.",
                "Pair with `postproc_min_sensitivity` as a hard floor if policy requires it.",
                "Check subgroup sensitivity gaps so gains are not concentrated in one group.",
                "Document why utility loss is acceptable relative to missed-case cost.",
            ],
        ),
        (
            "High cost of false positives (invasive workup / ICU escalation)",
            [
                "Use precision-first deferral (`reject_high_fp_risk`) or stricter thresholds.",
                "Aim to reduce unnecessary procedures and patient harm from over-triage.",
                "Track fairness side effect: one subgroup may get disproportionately deferred.",
                "Report coverage + subgroup coverage as first-class safety metrics.",
            ],
        ),
        (
            "Small cohort / registry-like dataset", [
                "Variance is high; single-point metrics can be noisy.",
                "Use seed sweeps and confidence intervals from benchmark runs.",
                "Avoid overfitting method params to tiny validation sets.",
                "Prefer simpler postproc policies unless strong evidence supports complex methods.",
            ]),
        (
            "Operational fairness audit (hospital quality team)", [
                "Primary ask: show gap reduction without unacceptable utility loss.",
                "Start with threshold methods and fairlearn postprocessing baselines.",
                "Then compare CF methods when sensitive attribute is likely non-causal.",
                "Always provide a rollback path (inference-time methods are reversible).",
            ]),
        (
            "Multi-site deployment", [
                "Method that helps at Site A can fail at Site B due to prevalence shifts.",
                "Audit per-site subgroup metrics and recalibrate thresholds on local validation data.",
                "Consider separate policy templates by site if justified by governance.",
                "Track drift and refresh decision thresholds periodically.",
            ]),
        (
            "Decision support with human review", [
                "Deferral methods fit well: model handles easy cases, clinicians handle uncertain cases.",
                "Pick target coverage according to staffing capacity and safety constraints.",
                "Use delta-based deferral when CF sensitivity is a concern.",
                "Document queue burden and turnaround impact as operational outcomes.",
            ]),
        (
            "Regulatory communication-ready report", [
                "Use report panel with explicit AUROC/AUPRC acceptance floors.",
                "Lead with clinical interpretation, then fairness + policy rationale.",
                "Include best/worst subgroup behavior and method caveats.",
                "State clearly that this is mitigation under constraints, not proof of no bias.",
            ]),
    ]

    for title, bullets in scenarios:
        with st.expander(title):
            for bullet in bullets:
                st.markdown(f"- {bullet}")


def _guidelines_tab() -> None:
    st.subheader("Practical step-by-step walkthrough")
    st.markdown(
        """
### 1) Frame the decision first
- What does a positive prediction *do* in the real workflow?
- Which error harms more: false negative, false positive, or defer-too-many?
- Which fairness notion is relevant to your governance setting?

### 2) Pick your role lens
- **Clinician:** prioritize safety endpoints (recall/NPV for rule-out, PPV for rule-in).
- **Regulator / policy:** prioritize parity definitions and subgroup transparency.
- **ML engineer:** prioritize reproducibility, calibration, and maintainability.

### 3) Start with baseline and low-complexity postprocessing
- Run `baseline`, `thresh_eopp`, and cost-sensitive thresholding first.
- Add fairlearn baselines if available.
- Use these as anchors before counterfactual methods.

### 4) Introduce counterfactual methods when justified
- Best fit when sensitive attribute influence appears spurious/proxy-like.
- If sensitive attribute is plausibly causal for outcome, utility harm is likely.
- Use Δ(x) and ablations to diagnose over-reliance on sensitive attributes.

### 5) Use deferral if humans can review
- Choose coverage based on real staffing and turnaround constraints.
- Inspect subgroup coverage; defer-only-one-group can create inequitable burden.

### 6) Set explicit acceptance floors
- Example: AUROC drop <= 0.03 and AUPRC drop <= 0.03.
- Keep fairness gains interpretable in operational counts, not only abstract gaps.

### 7) Document and monitor
- Save config, params, and rationale for chosen method.
- Re-evaluate on drifted data and new subgroup distributions.
- Keep rollback options ready (post-hoc methods are reversible by design).
        """
    )


def _method_wiki_tab() -> None:
    st.subheader("Method manual (detailed)")
    st.markdown("Each method entry includes intuition, notation, key params, and practical use notes.")

    docs = _method_docs()
    for method in sorted(ALL_UI_METHODS):
        entry = docs.get(method, _fallback_method_doc(method))
        with st.expander(f"{method}"):
            st.markdown(f"**What it does**: {entry['what']}  ")
            st.markdown(f"**Notation**: `{entry['notation']}`  ")
            st.markdown(f"**When to use**: {entry['when']}  ")
            st.markdown(f"**Watch-outs**: {entry['watch']}  ")
            st.markdown("**Parameters**")
            for p in entry["params"]:
                st.markdown(f"- `{p[0]}`: {p[1]}")
            st.markdown(f"**Intuitive example**: {entry['example']}")
            ref = METHOD_REFERENCES.get(method, "")
            if ref:
                st.markdown(f"**Reference**: {ref}")


def _metric_wiki_tab() -> None:
    st.subheader("Metric manual (detailed)")
    st.markdown("How to read each metric, what direction is better, and where it matters operationally.")

    sections = [
        (
            "Clinical metrics",
            [
                ("precision", "PPV", "TP/(TP+FP)", "Higher", "Rule-in trust; procedure burden control."),
                ("recall", "Sensitivity", "TP/(TP+FN)", "Higher", "Rule-out safety; missed-case minimization."),
                ("specificity", "TNR", "TN/(TN+FP)", "Higher", "Avoiding unnecessary escalation."),
                ("npv", "Negative predictive value", "TN/(TN+FN)", "Higher", "Confidence in negative decisions."),
                ("f1", "F1 score", "2PR/(P+R)", "Higher", "Balanced positive-class performance."),
                ("coverage", "Automation coverage", "1 - defer_rate", "Higher (contextual)", "Throughput under deferral policies."),
            ],
        ),
        (
            "ML quality metrics",
            [
                ("auroc", "ROC AUC", "AUC[TPR vs FPR]", "Higher", "Ranking quality across thresholds."),
                ("auprc", "PR AUC", "AUC[Precision vs Recall]", "Higher", "More informative in class imbalance."),
                ("accuracy", "Accuracy", "(TP+TN)/N", "Higher", "Overall correctness; can hide imbalance."),
                ("balanced_accuracy", "Balanced accuracy", "(TPR+TNR)/2", "Higher", "Class-balance aware accuracy."),
                ("brier", "Brier score", "mean((p-y)^2)", "Lower", "Probabilistic calibration + sharpness."),
                ("ece_10", "ECE (10-bin)", "sum bin-weighted confidence gap", "Lower", "Calibration reliability."),
            ],
        ),
        (
            "Fairness metrics",
            [
                ("dp_gap", "Demographic parity gap", "max_g P(yhat=1|A=g) - min_g ...", "Lower", "Selection-rate parity across groups."),
                ("eopp_gap", "Equal opportunity gap", "max_g TPR_g - min_g TPR_g", "Lower", "True-positive parity for eligible cases."),
                ("eodds_gap", "Equalized odds gap", "max(TPR gap, FPR gap)", "Lower", "Balanced parity on both positive and negative outcomes."),
                ("worst_group_accuracy", "Worst-group utility", "min_g accuracy_g", "Higher", "Protects against hidden subgroup collapse."),
                ("precision_gap", "PPV gap", "max_g PPV_g - min_g PPV_g", "Lower", "Predictive value parity."),
                ("specificity_gap", "Specificity gap", "max_g TNR_g - min_g TNR_g", "Lower", "False-positive burden parity."),
                ("cf_sensitivity_mean", "Counterfactual sensitivity", "mean_x[max_a f(x,a)-min_a f(x,a)]", "Lower", "How strongly predictions shift across counterfactual sensitive values."),
            ],
        ),
    ]

    for title, rows in sections:
        st.markdown(f"### {title}")
        for metric, label, notation, direction, scenario in rows:
            desc = METRIC_DESCRIPTIONS.get(metric, "")
            with st.expander(f"{metric} - {label}"):
                st.markdown(f"- **Definition**: {desc}")
                st.markdown(f"- **Notation**: `{notation}`")
                st.markdown(f"- **Direction**: {direction}")
                st.markdown(f"- **Typical use**: {scenario}")


def _benchmark_notes_tab() -> None:
    st.subheader("What local benchmark tables are already telling us")
    st.caption("These notes are pulled from local publication-style tables in `outputs/pub/tables`.")

    rows = _parse_pareto_rows()
    if not rows:
        st.info("No local pareto table found yet. Run benchmark + publication table scripts first.")
        return

    st.markdown("### Snapshot observations")
    st.markdown(
        """
- In several datasets, `cf_dro_kl` can drive DP gap close to zero but often at severe AUROC cost (near random in some cases).
- Randomized and threshold-style methods can offer gentler fairness-utility trade-offs.
- Deferral strategies (`reject_*`) often preserve or improve AUROC while shifting coverage burden.
- Fairlearn equalized-odds appears competitive on some clinical-style datasets from the local tables.
        """
    )

    st.markdown("### Pareto rows (from local `pareto_table.tex`)")
    for dataset, model, method, params, dp_gap, auroc in rows[:25]:
        st.markdown(
            f"- `{dataset}` / `{model}` -> `{method}` (dp_gap={dp_gap:.3f}, auroc={auroc:.3f})"
            + (f" with `{params}`" if params else "")
        )


def _extract_readme_excerpt() -> str:
    if not README_PATH.exists():
        return ""
    text = README_PATH.read_text(encoding="utf-8", errors="ignore")
    markers = [
        "# Scientific Motivation",
        "# Research Questions",
        "# Methods Implemented",
        "# What This Project Is Not",
    ]
    sections: List[str] = []
    for marker in markers:
        idx = text.find(marker)
        if idx < 0:
            continue
        end = text.find("\n# ", idx + 2)
        if end < 0:
            end = min(len(text), idx + 1400)
        sections.append(text[idx:end].strip())
    return "\n\n".join(sections[:3])


def _parse_pareto_rows() -> List[Tuple[str, str, str, str, float, float]]:
    if not PARETO_PATH.exists():
        return []
    rows: List[Tuple[str, str, str, str, float, float]] = []
    for raw in PARETO_PATH.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("\\") or "&" not in line:
            continue
        if line.startswith("dataset"):
            continue
        parts = [p.strip().rstrip("\\") for p in line.split("&")]
        if len(parts) < 6:
            continue
        try:
            rows.append((parts[0], parts[1], parts[2], parts[3], float(parts[4]), float(parts[5])))
        except Exception:
            continue
    return rows


def _fallback_method_doc(method: str) -> Dict[str, object]:
    return {
        "what": "Post-hoc or inference-time fairness strategy available in the benchmark engine.",
        "notation": "p' = g(p, A, y_val, params)",
        "when": "Use when you need an auditable mitigation without changing core data collection.",
        "watch": "Always compare against baseline AUROC/AUPRC and subgroup metrics.",
        "params": [("params", "Method-specific options; see parameter hints in the main app.")],
        "example": "Run this method with baseline and at least one threshold-based method for context.",
    }


def _method_docs() -> Dict[str, Dict[str, object]]:
    return {
        "baseline": {
            "what": "No mitigation: model probabilities are thresholded directly.",
            "notation": "p = f(x,a), yhat = 1[p >= t]",
            "when": "Always run first as your reference policy.",
            "watch": "Can look strong on AUROC while subgroup gaps remain high.",
            "params": [("threshold strategy", "youden / f1 / fixed")],
            "example": "Use baseline AUROC and AUPRC to set acceptance floors for all mitigations.",
        },
        "reweight_group": {
            "what": "Training-time sample reweighting so each sensitive group contributes more evenly.",
            "notation": "w_i proportional to 1 / count(A_i)",
            "when": "When retraining is allowed and you want a simple fairness-aware baseline.",
            "watch": "Can reduce ranking utility and may not fix all gap types.",
            "params": [("none", "weights derived from training group frequencies")],
            "example": "If one group is underrepresented, reweighting increases its influence in training.",
        },
        "reweight_group_label": {
            "what": "Training-time reweighting by group x label combinations.",
            "notation": "w_i proportional to 1 / count(A_i, y_i)",
            "when": "When imbalance exists both across groups and class labels.",
            "watch": "Can be noisier on small datasets due to sparse cells.",
            "params": [("none", "weights from group-label frequencies")],
            "example": "Useful when positive cases are scarce in specific subgroups.",
        },
        "thresh_eopp": {
            "what": "Fits group-specific thresholds to reduce TPR disparities.",
            "notation": "yhat = 1[p >= t_g] where g is group",
            "when": "Good default when equal-opportunity parity matters.",
            "watch": "Can increase FPR disparity and lower precision in some groups.",
            "params": [("validation split", "Thresholds fit on val only")],
            "example": "If one subgroup has lower sensitivity, this can lift it with tailored thresholds.",
        },
        "postproc_cost_sensitive": {
            "what": "Selects threshold by explicit false-negative/false-positive cost trade-off.",
            "notation": "t* = argmin_t fn_cost*FN(t) + fp_cost*FP(t)",
            "when": "Clinical settings with clear asymmetric harms.",
            "watch": "Fairness gaps are not directly optimized; audit after tuning.",
            "params": [("fn_cost", "weight for false negatives"), ("fp_cost", "weight for false positives")],
            "example": "Sepsis trigger where missed case cost is much higher than alert fatigue.",
        },
        "postproc_dp_randomized": {
            "what": "Randomized post-processing targeting parity in positive prediction rate.",
            "notation": "P(yhat=1|A=g) -> target_rate",
            "when": "Policy-driven parity in selection decisions.",
            "watch": "May reduce discrimination utility if target is aggressive.",
            "params": [("target_rate", "target positive prediction rate")],
            "example": "Access allocation policies where selection-rate parity is mandated.",
        },
        "postproc_eo_randomized": {
            "what": "Randomized/group-threshold post-processing for TPR parity targets.",
            "notation": "TPR_g -> target",
            "when": "When equal opportunity is primary fairness goal.",
            "watch": "May increase FPR and reduce PPV if TPR target is too high.",
            "params": [("target_mode", "max / mean / fixed"), ("target_value", "optional explicit TPR target")],
            "example": "Screening where missing positives must be balanced across groups.",
        },
        "postproc_min_sensitivity": {
            "what": "Guarantees per-group TPR floor via threshold adjustment.",
            "notation": "TPR_g >= min_tpr",
            "when": "Rule-out protocols with minimum safety requirement.",
            "watch": "Can strongly increase false positives and capacity burden.",
            "params": [("min_tpr", "required minimum sensitivity per group")],
            "example": "Set `min_tpr=0.92` to avoid subgroup under-detection.",
        },
        "postproc_eo_slack": {
            "what": "Constrains group TPRs within a tolerance band.",
            "notation": "|TPR_g - mean(TPR)| <= slack",
            "when": "When exact parity is unnecessary but large deviations are unacceptable.",
            "watch": "Slack too small can over-penalize utility.",
            "params": [("slack", "allowed TPR deviation")],
            "example": "Governance policy allows small parity gaps but not large outliers.",
        },
        "fairlearn_equalized_odds": {
            "what": "Fairlearn ThresholdOptimizer with equalized-odds objective.",
            "notation": "optimize randomized thresholds to align TPR and FPR",
            "when": "Strong baseline for postprocessing fairness comparisons.",
            "watch": "Sometimes introduces stochastic decisions; explain this clearly.",
            "params": [("none in UI", "uses Fairlearn defaults unless extended")],
            "example": "Useful as an external benchmark against custom methods.",
        },
        "fairlearn_demographic_parity": {
            "what": "Fairlearn ThresholdOptimizer with demographic-parity objective.",
            "notation": "align P(yhat=1|A=g)",
            "when": "Selection fairness/policy parity focus.",
            "watch": "Can hurt sensitivity in subgroups with different prevalence.",
            "params": [("none in UI", "uses Fairlearn defaults unless extended")],
            "example": "Compares well with randomized DP postprocessing.",
        },
        "cf_swap_majority": {
            "what": "Re-evaluates score after replacing sensitive value with majority group value.",
            "notation": "p' = f(x, a_majority)",
            "when": "Quick stress-test of sensitive-attribute dependence.",
            "watch": "Can be unstable if majority value is not semantically valid for all samples.",
            "params": [("none", "uses majority group from training distribution")],
            "example": "If scores barely change, model may already be weakly sensitive to A.",
        },
        "cf_avg_uniform": {
            "what": "Averages model score over all sensitive values with uniform weights.",
            "notation": "p' = (1/|A|) * sum_a f(x,a)",
            "when": "Default counterfactual averaging baseline.",
            "watch": "Assumes all sensitive values equally plausible for each sample.",
            "params": [("none", "uniform weighting")],
            "example": "Reduces direct A-dependence by smoothing across hypothetical groups.",
        },
        "cf_avg_empirical": {
            "what": "Counterfactual averaging weighted by empirical training prevalence P(A).",
            "notation": "p' = sum_a P_hat(a)*f(x,a)",
            "when": "When deployment distribution resembles training prevalence.",
            "watch": "Encodes historical prevalence; may preserve structural imbalance.",
            "params": [("none", "uses empirical P(A)")],
            "example": "More conservative than uniform averaging in skewed datasets.",
        },
        "cf_avg_empirical_logit": {
            "what": "Empirical-weighted CF averaging in logit space before mapping back to probability.",
            "notation": "p' = sigma(sum_a P_hat(a) * logit(f(x,a)))",
            "when": "When you want smoother aggregation near probability extremes.",
            "watch": "Interpretation is less direct than probability-space averaging.",
            "params": [("none", "uses empirical P(A) in logit space")],
            "example": "Can stabilize averaging when some counterfactual scores are near 0 or 1.",
        },
        "cf_avg_uniform_logit": {
            "what": "Uniform CF averaging in logit space.",
            "notation": "p' = sigma((1/|A|) * sum_a logit(f(x,a)))",
            "when": "Alternative to probability-space uniform averaging.",
            "watch": "May behave differently in tails compared with probability averaging.",
            "params": [("none", "uniform logit-space averaging")],
            "example": "Useful sensitivity check against `cf_avg_uniform`.",
        },
        "cf_avg_conditional": {
            "what": "Counterfactual averaging weighted by estimated P(A|X), optionally temperature-smoothed.",
            "notation": "p' = sum_a P_hat(a|x) * f(x,a)",
            "when": "When group membership plausibility depends on covariates.",
            "watch": "Can leak proxy structure if P(A|X) model is too strong.",
            "params": [("weight_source", "conditional / empirical / uniform"), ("temperature", "smooths conditional weights")],
            "example": "Temperature>1 pulls weights toward uniform and reduces overconfidence.",
        },
        "cf_avg_conditional_logit": {
            "what": "Conditional-weight CF averaging in logit space with optional temperature.",
            "notation": "p' = sigma(sum_a P_hat(a|x) * logit(f(x,a)))",
            "when": "When conditional plausibility matters and you prefer logit aggregation geometry.",
            "watch": "Needs careful validation; can be sensitive to P(A|X) misspecification.",
            "params": [("weight_source", "conditional / empirical / uniform"), ("temperature", "weight smoothing")],
            "example": "Useful variant when probability-space averaging appears over-smoothed.",
        },
        "cf_avg_learned": {
            "what": "Learns CF aggregation weights from validation objective under fairness/utility constraints.",
            "notation": "p' = sum_a w_a * f(x,a), w learned on val",
            "when": "When you want data-driven blending rather than fixed priors.",
            "watch": "Risk of validation overfit on small cohorts.",
            "params": [("epsilon", "utility tolerance in constrained search")],
            "example": "Lets data choose blend strength if one group dominates utility signal.",
        },
        "cf_worstcase_min": {
            "what": "Uses worst-case counterfactual score across sensitive values.",
            "notation": "p' = min_a f(x,a)",
            "when": "Risk-averse settings where optimistic group-specific boosts are undesirable.",
            "watch": "Can be pessimistic and reduce recall significantly.",
            "params": [("none", "deterministic min over sensitive values")],
            "example": "Safety-first policy where uncertain benefits are discounted.",
        },
        "cf_dro_kl": {
            "what": "Distributionally robust counterfactual aggregation via KL-regularized soft-min.",
            "notation": "p' = softmin_tau({f(x,a)})",
            "when": "When you want explicit robustness against sensitive-value shifts.",
            "watch": "Low tau can collapse utility (often visible as AUROC drop).",
            "params": [("tau", "robustness temperature"), ("weight_source", "prior over A")],
            "example": "Useful for stress-testing fairness-vs-utility frontier, not always final deployment choice.",
        },
        "cf_dro_kl_constrained": {
            "what": "Searches DRO aggressiveness under an AUROC-drop constraint.",
            "notation": "choose tau s.t. AUROC_drop <= epsilon",
            "when": "When you need robust method with explicit utility safeguard.",
            "watch": "Constraint may select near-baseline behavior if fairness gains are expensive.",
            "params": [("epsilon", "max AUROC drop"), ("tau_max", "max search range"), ("search_steps", "search budget")],
            "example": "Good when governance requires fairness change without breaking discrimination floor.",
        },
        "cf_sensitivity": {
            "what": "Computes counterfactual sensitivity Δ(x) diagnostics.",
            "notation": "Delta(x)=max_a f(x,a)-min_a f(x,a)",
            "when": "Audit phase: quantify how strongly predictions depend on A.",
            "watch": "Low Δ does not imply fairness by itself; still check parity outcomes.",
            "params": [("none", "diagnostic method")],
            "example": "Find high-Δ subgroup pockets before enabling deferral.",
        },
        "reject_high_delta": {
            "what": "Defers cases with highest counterfactual sensitivity.",
            "notation": "defer if Delta(x) > threshold",
            "when": "Human-in-the-loop workflows with uncertain fairness-sensitive cases.",
            "watch": "Coverage burden may become uneven across groups.",
            "params": [("coverage", "target non-deferred share"), ("delta_threshold", "manual threshold")],
            "example": "Auto-handle stable cases, send unstable cases to clinician review.",
        },
        "reject_high_delta_cascade": {
            "what": "Defers high-delta cases to a secondary model that excludes sensitive attribute.",
            "notation": "if Delta(x)>tau use f_secondary(x), else f_primary(x,a)",
            "when": "When you want mitigation without full abstention on unstable samples.",
            "watch": "Secondary model quality can bottleneck overall utility.",
            "params": [("coverage", "target retained share"), ("delta_threshold", "switch threshold")],
            "example": "Escalate fairness-sensitive cases to a model with reduced direct A dependence.",
        },
        "reject_high_error_risk": {
            "what": "Defers low-confidence cases based on predicted error risk.",
            "notation": "risk(x) from p and yhat; defer if risk > threshold",
            "when": "To improve aggregate accuracy/F1 under review capacity.",
            "watch": "May not directly reduce fairness gaps without additional checks.",
            "params": [("coverage", "target retained share"), ("mode", "balanced / precision"), ("score_threshold", "manual cutoff")],
            "example": "Great for triage queues where uncertain cases can be reviewed.",
        },
        "reject_high_fp_risk": {
            "what": "Precision-first deferral focused on ambiguous positive predictions.",
            "notation": "for positives, risk=1-p",
            "when": "When false-positive harm is high.",
            "watch": "Can lower sensitivity and create subgroup coverage imbalance.",
            "params": [("coverage", "target retained share"), ("mode", "precision"), ("score_threshold", "manual cutoff")],
            "example": "Use for invasive downstream testing pathways.",
        },
        "reweight_aif360": {
            "what": "AIF360 preprocessing that reweights train samples by group and label.",
            "notation": "w_i = function(A_i, y_i); train with sample_weight",
            "when": "When retraining is acceptable and you want AIF360 baseline parity handling.",
            "watch": "Training-time method; retrains model with AIF360-derived sample weights.",
            "params": [("none", "standard AIF360 reweighing")],
            "example": "Good comparator against in-house reweight implementations.",
        },
        "aif360_eodds_lp": {
            "what": "AIF360 LP-based equalized-odds postprocessing on validation predictions.",
            "notation": "postprocess yhat to reduce TPR/FPR disparity",
            "when": "Direct EO-focused post-hoc baseline.",
            "watch": "May introduce stochasticity and utility trade-off.",
            "params": [("none", "fit on validation set")],
            "example": "Compare against fairlearn_eodds in same setting.",
        },
        "aif360_calibrated_eodds": {
            "what": "AIF360 calibrated equalized-odds postprocessing with cost constraints.",
            "notation": "EO-constrained calibrated decision adjustments",
            "when": "When cost preference should shape EO balancing.",
            "watch": "Sensitive to calibration quality of incoming probabilities.",
            "params": [("cost_constraint", "weighted / fpr / fnr")],
            "example": "Choose fnr if missing positives is your main concern.",
        },
    }


if __name__ == "__main__":
    main()
