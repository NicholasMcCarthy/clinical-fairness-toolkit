from __future__ import annotations

import streamlit as st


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
    st.set_page_config(page_title="Fairness Glossary", page_icon="📚", layout="wide")
    _render_sidebar()
    st.title("Glossary")
    st.caption("A practical manual of terms used throughout Fairness Adjustment Lab.")

    tabs = st.tabs(["Fairness Terms", "Clinical Evaluation Terms", "Method Terms", "Governance & Ops Terms"])

    with tabs[0]:
        _fairness_terms()
    with tabs[1]:
        _clinical_terms()
    with tabs[2]:
        _method_terms()
    with tabs[3]:
        _ops_terms()


def _fairness_terms() -> None:
    st.subheader("Core fairness concepts")
    terms = {
        "Sensitive attribute": "A protected or policy-relevant variable (e.g., sex, race, age-band) used to audit or constrain disparities.",
        "Primary sensitive attribute": "The main group variable used for mitigation and fairness reporting.",
        "Secondary sensitive attribute": "Additional attribute tracked for extra fairness diagnostics.",
        "Intersectional attribute": "A combined attribute (e.g., sex|race) used to detect hidden subgroup harms.",
        "Demographic parity (DP)": "Parity of positive prediction rates across groups: P(yhat=1|A=g).",
        "DP gap": "Difference between max and min group positive rates. Lower is better.",
        "Equal opportunity (EOpp)": "Parity of true positive rates across groups.",
        "EOpp gap": "Difference between max and min group TPR. Lower is better.",
        "Equalized odds (EOdds)": "Parity of both TPR and FPR across groups.",
        "EOdds gap": "A summary disparity using TPR and FPR differences. Lower is better.",
        "Fairness gerrymandering": "Appearing fair on broad groups while harming intersectional subgroups.",
        "Worst-group accuracy": "Minimum subgroup accuracy. Helps prevent subgroup collapse.",
        "Parity-utility trade-off": "Reducing disparity often changes discrimination/calibration and vice versa.",
        "Calibration fairness": "Whether probability scores are equally reliable across groups.",
    }
    for term, meaning in terms.items():
        with st.expander(term):
            st.markdown(meaning)


def _clinical_terms() -> None:
    st.subheader("Clinical evaluation language")
    terms = {
        "Rule-out": "Use model primarily to safely exclude disease. Usually recall/NPV-driven.",
        "Rule-in": "Use model to confidently identify likely positives. Usually PPV/precision-driven.",
        "False negative (FN)": "Missed true case. Usually high safety concern in acute conditions.",
        "False positive (FP)": "Predicted positive when true negative. Can trigger unnecessary tests/procedures.",
        "Sensitivity (Recall, TPR)": "TP/(TP+FN). High values reduce misses.",
        "Specificity (TNR)": "TN/(TN+FP). High values reduce over-treatment/over-alerting.",
        "PPV (Precision)": "TP/(TP+FP). Trustworthiness of positive calls.",
        "NPV": "TN/(TN+FN). Trustworthiness of negative calls.",
        "AUPRC": "Especially useful for rare disease because it reflects precision-recall balance.",
        "Deferral policy": "Model abstains on uncertain cases; humans review those cases.",
        "Coverage": "Fraction of cases handled automatically (not deferred).",
        "Capacity-aware tuning": "Adjust thresholds/coverage to fit clinician workload constraints.",
        "Clinical utility": "Real-world consequence profile, not just abstract metric improvements.",
    }
    for term, meaning in terms.items():
        with st.expander(term):
            st.markdown(meaning)


def _method_terms() -> None:
    st.subheader("Method and modeling terms")
    terms = {
        "Inference-time mitigation": "Adjust predictions without retraining model weights.",
        "Post-hoc mitigation": "Apply adjustments after model training using validation behavior.",
        "Counterfactual prediction": "Score obtained by changing sensitive attribute while holding other features fixed.",
        "Counterfactual averaging": "Aggregate f(x,a) over possible a values (uniform/empirical/conditional).",
        "Swap-to-majority": "Replace A with majority-group value and score once.",
        "Worst-case (min-over-A)": "Use the minimum counterfactual score over sensitive values.",
        "CF sensitivity Delta(x)": "max_a f(x,a) - min_a f(x,a): dependence on sensitive value for sample x.",
        "KL-DRO soft-min": "Robust aggregation that interpolates between average and worst-case via temperature/radius.",
        "Constrained DRO": "Choose robustness strength under utility guardrail (e.g., AUROC drop limit).",
        "Threshold post-processing": "Set one or more thresholds using validation outcomes.",
        "Group threshold": "Threshold that depends on sensitive group membership.",
        "Reweighing": "Training-time sample weighting to rebalance group-label distributions.",
        "Calibration": "Alignment between predicted probabilities and observed outcomes.",
        "Temperature (conditional CF)": "Smoothness control for P(A|X)-based weights.",
    }
    for term, meaning in terms.items():
        with st.expander(term):
            st.markdown(meaning)


def _ops_terms() -> None:
    st.subheader("Governance, regulation, and operations")
    terms = {
        "Acceptance floor": "Minimum acceptable utility after mitigation (e.g., baseline AUROC - 0.03).",
        "Audit trail": "Saved config, predictions, metrics, and method parameters for reproducibility.",
        "Reversibility": "Ability to disable mitigation without retraining the core model.",
        "Deployment constraint": "Why retraining may be infeasible (locked vendor model, policy timing, compute, regulation).",
        "Model card addendum": "Documentation section describing mitigation policy and observed trade-offs.",
        "Subgroup drift": "Changes in subgroup prevalence or behavior over time that alter fairness outcomes.",
        "Policy objective": "What fairness target is being optimized (DP, EOpp, EOdds, coverage fairness, etc.).",
        "Human-in-the-loop": "Operational design where model and experts share decision load.",
        "Rollback plan": "Predefined process to return to baseline if mitigation harms safety or performance.",
        "No free lunch in fairness": "Improving one fairness criterion can worsen another or utility metric.",
    }
    for term, meaning in terms.items():
        with st.expander(term):
            st.markdown(meaning)


if __name__ == "__main__":
    main()
