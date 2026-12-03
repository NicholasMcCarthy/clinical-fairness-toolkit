"""Build standalone modular dataset configs from task matrices and source context.

Source-derived example context is supplied; institutional approvals, consent,
funding and patient involvement remain null for the analyst to complete.
"""
import copy
from pathlib import Path
import yaml
from cft.runtime.task_benchmark import plan_task_benchmark
from cft.posthoc.catalog import native_methods
from cft.posthoc.binary_external import BINARY_COMPARISONS

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = {
 'diabetes_uci': ('Diabetes early readmission', 'Historical Diabetes 130-US hospital encounters, restricted by the binary loader to recorded Male/Female categories.', 'Retrospective discharge-time early-readmission audit; compare subgroup predictive performance without deploying a care policy.', 'Recorded readmission within 30 days after discharge versus later/no recorded readmission.', 'https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008', 'Encounter-level hospital records; whole patients remain in one partition.'),
 'heart_failure_clinical': ('Heart Failure recorded mortality', 'Public Heart Failure Clinical Records cohort with recorded sex and baseline measurements.', 'Retrospective research audit of the recorded variable-follow-up death indicator.', 'Death during the recorded observation period; not a uniform-horizon survival outcome.', 'https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records', 'Baseline clinical measurements; follow-up time is excluded from predictors. A survival task is needed for censoring-aware prognosis.'),
 'support2': ('SUPPORT2 in-hospital mortality', 'Historical seriously ill hospitalized adults in SUPPORT2 with recorded sex and available race audit categories.', 'Retrospective in-hospital mortality audit; individual predictor availability needs review before any prospective clinical use.', 'The hospdead inpatient-episode outcome, distinct from long-term death-time modelling.', 'https://hbiostat.org/data/repo/supportdesc', 'Exclude prior-model aps/sps/surv2m/surv6m findings, average TISS over days 3–25, and loader-defined outcome/cost/follow-up fields.'),
 'meps': ('MEPS 2015 healthcare utilization', 'AIF360 panel-19 selection from MEPS HC-181, 2015; constructed non-Hispanic White versus all-other race/ethnicity groups.', 'Historical unweighted sample audit of high/low utilization; no claim to measure unmet need or future disease risk.', '2015 composite utilization of office/outpatient/emergency visits, inpatient nights and home-health days; high utilization is at least ten.', 'https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-181', 'Person-row sample partitions. The AIF360 binary adapter does not retain a dwelling key; household independence and survey-population inference are not established.'),
 'diabetes_multiclass': ('Diabetes readmission categories', 'Public Diabetes 130-US hospital encounters with recorded Male/Female gender; Unknown/Invalid gender records excluded.', 'Retrospective discharge-time three-category readmission audit; preserve a joint single-label classifier.', 'Recorded <30-day, >30-day and NO readmission categories; NO is not proof of lifelong event absence.', 'https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008', 'Use patient_nbr to keep all encounters for a patient in one partition. Audit-only attributes and identifiers are excluded from predictors.'),
 'hcv': ('HCV donor and disease categories', 'Public HCV laboratory dataset containing donor, suspected-donor and liver-disease categories.', 'Exploratory laboratory-based multiclass audit, with special attention to rare categories and subgroup support.', 'Contemporaneous five-category classification; no future prediction horizon is asserted.', 'https://archive.ics.uci.edu/dataset/571/hcv+data', 'Recorded laboratory measurements and age; recorded Sex and derived AgeBand are audit fields. The labels are not a uniformly spaced numeric severity scale.'),
 'diabetes_progression': ('Diabetes quantitative progression', 'The 442-observation scikit-learn diabetes progression dataset; original recorded sex codes retained.', 'Exploratory regression error and bias audit; maintain the continuous target and its source scale.', 'Quantitative disease-progression measure one year after baseline; not a diabetes diagnosis or HbA1c value.', 'https://scikit-learn.org/1.4/datasets/toy_dataset.html#diabetes-dataset', 'Baseline predictors; no unsupported Male/Female mapping is invented for the original sex codes.'),
 'meps_expenditure': ('MEPS 2023 expenditure', 'MEPS HC-251 people with positive full-year PERWT23F person weights; recorded SEX and RACETHX categories.', 'Illustrative contemporaneous conditional-mean annual expenditure audit with demographic, health-status, function and diagnosed-condition predictors; no prospective start-of-year forecast or clinical-need claim.', 'Calendar-year 2023 total expenditure TOTEXP23 in US dollars; no prospective next-year claim.', 'https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-251', 'DUID groups dwellings across partitions. FAMIDYR is a reused family letter, not a global identifier. Expenditure components are excluded; supplied person weights are used without full complex-survey uncertainty.'),
 'support2_survival': ('SUPPORT2 landmark survival', 'SUPPORT2 patients alive and observed beyond the day-three survivor landmark.', 'Retrospective right-censored all-cause survival audit; model durations and event indicators without coercing censored cases into negatives.', '180 and 365 days after the day-three landmark; primary horizon 180 days.', 'https://hbiostat.org/data/repo/supportdesc', 'Condition on observed duration exceeding day three, then subtract three days. Baseline/day-three physiology only; individual-record measurement timing needs review.'),
 'flchain': ('FLCHAIN survival', 'Historical serum free-light-chain cohort, age 50 and older, with positive recorded duration; three same-day deaths excluded.', 'Retrospective right-censored all-cause survival audit using explicitly listed laboratory predictors.', '365, 1095 and 1825 days after baseline; primary horizon 1825 days.', 'https://scikit-survival.readthedocs.io/en/v0.23.1/api/generated/sksurv.datasets.load_flchain.html', 'Baseline day zero. Exclude zero-duration source events without adding epsilon or recoding them as censoring. Death, follow-up and future cause-of-death fields are excluded from predictors.'),
}


def main():
    destination = ROOT/'configs/datasets';destination.mkdir(exist_ok=True)
    count = 0
    for task in ('binary','multiclass','regression','survival'):
        _, plans = plan_task_benchmark(ROOT/f'configs/benchmarks/{task}.yaml')
        chosen = {}
        for plan in plans:
            chosen.setdefault(plan['dataset'],plan['config'])
        for name, source in chosen.items():
            cfg = copy.deepcopy(source)
            cfg.pop('provenance',None)
            title,population,use,horizon,url,design = CONTEXT[name]
            if name == 'meps_expenditure': cfg['dataset']['group_id']='DUID'
            if task == 'binary': cfg['dataset']['force_rebuild']=True
            if name == 'support2': cfg['dataset']['drop_columns']=['aps','sps','surv2m','surv6m','avtisst']
            cfg['dataset']['outcome_unit'] = 'USD' if name == 'meps_expenditure' else ('source progression units' if task == 'regression' else 'not applicable')
            reporting = cfg['reporting']
            reporting['methods']=['baseline'];cfg['method']={'name':'baseline','params':{}}
            reporting['project']={'name':title,'intended_use':use,'target_population':population,
                'clinical_setting':'Historical public research data; no prospective deployment.',
                'prediction_horizon':horizon,'decision_consequence':'Research comparison only; no clinical action or human review service is deployed.',
                'intended_users':['clinical researchers','model auditors']}
            reporting['attestations']={
                'source_documentation':url,'prediction_origin':design,
                'evaluation_design':'Prespecified seed 42 and approximately 64% training, 16% validation and 20% test; grouping follows the recorded dataset contract. Base models are untuned.',
                'predictors':'The resolved predictor list and model parameters are recorded in evidence. Sensitive/audit attributes are excluded in native baselines.',
                'preprocessing':'Fit imputation and encoding/scaling on training only; do not impute outcomes or event indicators.',
                'missingness_policy':'Retain explicit Unknown audit categories where supported. Interpret recorded codes using source documentation.',
                'audit_group_definitions':'Use the configured primary, secondary and intersectional attributes. Age bands, if configured, are research choices rather than mandatory reporting-guideline categories.',
                'data_availability_statement':'Public source data are cached locally; input provenance and software versions accompany evidence.',
                'ethics_approval':None,'consent_or_waiver':None,'patient_public_involvement':None,'funding':None,'competing_interests':None}
            if name == 'meps_expenditure':
                reporting['attestations']['model_target']='Conditional mean of annual total expenditure TOTEXP23 in USD, including zero spending. Predictors come from the same-year consolidated file; round-31 fields and ever-diagnosed conditions do not establish start-of-year availability.'
                reporting['attestations']['modelling_reference']='Adapted modelling strategy: scikit-learn Tweedie regression on insurance claims; compound Poisson-Gamma GLM with log link. MEPS survey weights are population weights, not insurance exposure.'
                reporting['attestations']['modelling_reference_url']='https://scikit-learn.org/1.4/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html'
                reporting['attestations']['preprocessing']='Training-only imputation/scaling/encoding. Retain categorical reserved codes, including inapplicable, as explicit categories; negative numeric measurements are missing. Normalize training weights to mean one for fitting; use original survey weights for evaluation.'
                reporting['attestations']['predictors']='Age, education, early-round perceived physical/mental health and functional limitations, and recorded diagnosed conditions; full list in resolved config. SEX/RACETHX and derived AgeBand audit columns are excluded from predictors. No expenditure components or utilization totals are predictors.'
            if name == 'diabetes_multiclass':
                cfg['dataset']['exclude_values']={'gender':['Unknown/Invalid','Unknown']}
                reporting['attestations']['cohort_exclusions']='Exclude records with Unknown/Invalid or missing/Unknown recorded gender before splitting. All three readmission outcome categories are retained. Missing race remains an explicit audit category.'
                reporting['attestations']['missingness_policy']='Exclude unspecified primary gender categories as configured; retain missing race as Unknown. Other predictor missingness uses the configured preprocessing.'
            if task == 'survival':
                reporting['attestations']['censoring_assumptions']='Pooled training censoring estimates transported to test; independent censoring and sufficient horizon support are assumed, not established by the source.'
            report=reporting['report'];report['font_family']='hybrid';report['small_group_gaps']='include_with_warning'
            report['output_dir']=f'outputs/reports/{task}/{name}'
            report['notices']=['Source-derived example context is supplied for a retrospective research audit. Institutional attestations remain for the analyst to complete.']
            path=destination/f'{task}_{name}.yaml';path.write_text(yaml.safe_dump(cfg,sort_keys=False,allow_unicode=True),encoding='utf-8')
            comparison=copy.deepcopy(cfg);comparison['reporting']['methods']=['baseline']+(list(BINARY_COMPARISONS) if task=='binary' else native_methods(task))
            comparison['reporting']['project']['name'] += ' — post-processing comparison'
            comparison['reporting']['attestations']['evaluation_design'] += ' Postprocessors fit validation only; all comparisons use the untouched test cohort.'
            comparison['reporting']['report']['output_dir']=f'outputs/comparisons/{task}/{name}'
            comparison['posthoc']={'multiclass_lp':{'constraint':'dp'},'multiclass_fairprojection':{'constraint':'dp','tolerance':.02},
                'multiclass_ot_dp':{'constraint':'dp','tolerance':.02},'multiclass_linearpost':{'constraint':'dp','tolerance':.02}} if task=='multiclass' else (
                {'regression_partial_transport':{'alpha':.5},'regression_group_conformal':{'miscoverage':.1}} if task=='regression' else
                {'survival_multicalibration':{'censoring_strata':[cfg['dataset']['sensitive_attr']]},'survival_csd':{'allow_linear_tail':True,'n_samples':128}} if task=='survival' else {})
            if task == 'binary':
                comparison.pop('posthoc',None)
                reference={'diabetes_uci':'Male','heart_failure_clinical':'1','support2':'male','meps':'White'}[name]
                comparison['reporting']['method_configs']={
                    'postproc_min_specificity':{'min_tnr':.9,'min_denominator':5},
                    'postproc_min_npv':{'min_npv':.9,'min_denominator':5},
                    'postproc_min_ppv':{'min_ppv':.5,'min_denominator':5},
                    'postproc_min_sensitivity':{'min_tpr':.9}, 'deferral_uncertainty':{'coverage':.9},
                    'fairlearn_dp':{'objective':'balanced_accuracy_score','tol':.02},
                    'fairlearn_eopp':{'objective':'balanced_accuracy_score','tol':.02},
                    'fairlearn_eodds':{'objective':'balanced_accuracy_score','tol':None},
                    'aif360_eodds_lp':{'reference_group':reference},
                    'aif360_calibrated_eodds':{'reference_group':reference,'cost_constraint':'weighted'},
                    'aif360_reject_option':{'reference_group':reference,'tol':.05,'num_class_thresh':50,'num_roc_margin':15}}
                comparison['reporting']['report']['notices'].append('Intervention settings are prespecified comparisons, not test-selected winners. Sensitivity floors and deferral budgets are illustrative. AIF360 reference-group roles are algorithm conventions, not clinical privilege declarations; positive labels are the recorded outcome/risk flag.')
            if task == 'survival': comparison['reporting']['report']['notices'].append('CSD comparison explicitly opts into modelled linear tails and Monte Carlo KM sampling; these are calibration assumptions, not observed events or clinical fairness guarantees.')
            folder=ROOT/'configs/comparisons';folder.mkdir(exist_ok=True)
            (folder/path.name).write_text(yaml.safe_dump(comparison,sort_keys=False,allow_unicode=True),encoding='utf-8')
            count += 1
    print(f'Saved {count} complete baseline dataset configurations and ten optional comparison profiles.')


if __name__=='__main__':main()
