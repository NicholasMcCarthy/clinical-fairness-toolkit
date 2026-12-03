"""Reproducible clinical report fixtures (run from the repository root).

conda run -n cft python scripts/generate_sample_clinical_reports.py
Add --refresh to rerun experiments; default reuses locally saved fixture runs.
Dependencies: cft core, matplotlib and reportlab. No external PDF service.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
from xml.sax.saxutils import escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak, Image
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from sklearn.calibration import calibration_curve
from threadpoolctl import threadpool_limits

from cft.cli import _run_one
from cft.reporting.evidence import build_evidence_bundle, map_evidence_to_framework
from cft.reporting.render import render_html_report, write_report_outputs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "pdf" / "clinical_samples"
METHODS = {
    "postproc_min_sensitivity": ({"min_tpr": .9}, "Sensitivity floor", "Target >=90% sensitivity per gender on validation; test attainment is not guaranteed."),
    "postproc_eopp_slack": ({"slack": .05}, "Equal opportunity", "Permit a validation sensitivity gap of 0.05; inspect specificity and PPV trade-offs."),
    "postproc_recalibrate_group": ({}, "Group calibration", "Repair group probability calibration; does not guarantee equal error rates."),
    "postproc_cost_sensitive": ({"fn_cost": 5., "fp_cost": 1.}, "Cost-sensitive", "Illustrative missed-case:false-alarm cost ratio 5:1, not a clinically established ratio."),
    "deferral_uncertainty": ({"signal": "margin", "coverage": .9}, "Uncertainty deferral", "Target 90% validation coverage; uncertain cases require a separate review pathway."),
}


def fmt(x, percent=False):
    if x is None or not np.isfinite(float(x)):
        return "Not estimable"
    return f"{100*float(x):.1f}%" if percent else f"{float(x):.3f}"


def wilson(k, n):
    if not n:
        return "Not estimable"
    z = 1.959964
    p = k/n
    mid = (p+z*z/(2*n))/(1+z*z/n)
    half = z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return f"{100*p:.1f}% ({100*(mid-half):.1f}-{100*(mid+half):.1f})"


def generate(which, refresh=False):
    baseline_only = which == "heart_failure_baseline"
    source = "report_heart_failure.yaml" if baseline_only else "report_diabetes_intersectional.yaml"
    cfg = yaml.safe_load((ROOT / "configs" / source).read_text(encoding="utf-8"))
    folder = OUT / which
    folder.mkdir(parents=True, exist_ok=True)
    cfg["model"] = {"name": "logreg", "params": {"C": 1., "max_iter": 1000}, "calibration": "none"}
    cfg["metrics"]["compute_delta_baseline"] = False
    cfg["outputs"] = {"runs_dir": str(folder / "runs"), "results_csv": str(folder / "results.csv")}
    report = cfg["reporting"]
    report["methods"] = ["baseline"] + ([] if baseline_only else list(METHODS))
    report["method_configs"] = {} if baseline_only else {k: v[0] for k,v in METHODS.items()}
    report["project"]["name"] = "Heart failure / baseline audit" if baseline_only else "Diabetes readmission / post-hoc comparison"
    report["project"]["intended_use"] = "Illustrative retrospective toolkit evaluation. No patient-care decisions or deployment recommendation."
    report["project"]["target_population"] = "Patients represented in the public UCI Heart Failure Clinical Records dataset." if baseline_only else "Hospital encounters represented in the public UCI Diabetes 130-US Hospitals dataset (1999-2008)."
    report["project"]["prediction_horizon"] = "Death during variable follow-up; not a fixed prospective horizon." if baseline_only else "Readmission within 30 days."
    report["attestations"] = {
        "ethics_approval": "No project-specific ethics determination supplied; public availability is not an ethics waiver.",
        "consent_or_waiver": "Source dataset governance applies; no new consent or waiver asserted.",
        "patient_public_involvement": "None for this software demonstration.",
        "data_availability_statement": "https://archive.ics.uci.edu/dataset/519" if baseline_only else "https://archive.ics.uci.edu/dataset/296",
        "protocol_url": None,
    }
    report["report"]["output_dir"] = str(folder)
    (folder / "sample_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    results = []
    config_digest = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()
    for method in report["methods"]:
        cache = folder / "fixture_runs" / method
        cache.mkdir(parents=True, exist_ok=True)
        signature = cache / "config.sha256"
        if refresh or not (cache / "metrics.json").exists() or not signature.exists() or signature.read_text() != config_digest:
            run_cfg = copy.deepcopy(cfg)
            run_cfg["method"] = {"name": method, "params": report["method_configs"].get(method, {})}
            metrics, preds = _run_one(run_cfg, method)
            (cache / "metrics.json").write_text(json.dumps(metrics, default=str), encoding="utf-8")
            preds.to_parquet(cache / "preds.parquet", index=False)
            signature.write_text(config_digest)
        else:
            metrics = json.loads((cache / "metrics.json").read_text(encoding="utf-8"))
            preds = pd.read_parquet(cache / "preds.parquet")
        if any(v for k,v in metrics["test"].items() if "skipped" in k):
            raise RuntimeError(f"Method {method} was skipped; refusing a misleading sample")
        results.append((method, metrics, preds))
        print(which, method, "complete", flush=True)
    b = build_evidence_bundle(results[0][1], results[0][2], cfg, reporting_cfg=report,
                              methods_results=None if baseline_only else results)
    b.framework_evidence_maps["tripod_ai"] = map_evidence_to_framework(b, "tripod_ai")
    write_report_outputs(str(folder), b, render_html_report(b, framework_items=b.framework_evidence_maps["tripod_ai"]))
    make_pdf(folder, cfg, b, results, baseline_only)
    manifest = {"sample": which, "config_sha256": config_digest, "methods": report["methods"],
                "toolkit_version": version("cft"), "pdf": str(folder / "report.pdf"),
                "regenerate": "conda run -n cft python scripts/generate_sample_clinical_reports.py --refresh"}
    (folder / "sample_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def make_pdf(folder, cfg, b, results, baseline_only):
    # Embed installed font files; do not redistribute proprietary system fonts.
    font_dir = Path(os.environ.get('CFT_REPORT_FONT_DIR', 'C:/Windows/Fonts'))
    for name, filename in [('ReportMono','consola.ttf'), ('ReportMonoBold','consolab.ttf')]:
        font_path = font_dir / filename
        if not font_path.exists():
            raise FileNotFoundError(f'{font_path}: set CFT_REPORT_FONT_DIR to installed Consolas font files')
        pdfmetrics.registerFont(TTFont(name, str(font_path)))
    styles = {
        "body": ParagraphStyle("body", fontName="ReportMono", fontSize=9.2, leading=13, spaceAfter=7, textColor=colors.black),
        "small": ParagraphStyle("small", fontName="ReportMono", fontSize=8, leading=11, textColor=colors.black),
        "h": ParagraphStyle("h", fontName="ReportMonoBold", fontSize=12, leading=16, spaceAfter=12, textColor=colors.black),
        "title": ParagraphStyle("title", fontName="ReportMonoBold", fontSize=17, leading=21, spaceAfter=14, textColor=colors.black),
    }
    story = []
    def p(t, style="body"):
        return Paragraph(escape(str(t)), styles[style])
    def para(t): story.append(p(t))
    def supplied(t, style='body'):
        return Paragraph('<font color="#2463A6">' + escape(str(t)) + '</font>', styles[style])
    def user_para(t): story.append(supplied(t))
    def heading(t): story.append(p(t, "h"))
    def table(headers, rows, widths=None):
        data = [[p(x,"small") for x in headers]] + [[x if isinstance(x,Paragraph) else p(x,"small") for x in row] for row in rows]
        t = Table(data, colWidths=widths or [499/len(headers)]*len(headers), repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([("VALIGN",(0,0),(-1,-1),"TOP"),("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eeeeee")),("LINEBELOW",(0,0),(-1,0),.6,colors.grey),("LINEBELOW",(0,1),(-1,-1),.25,colors.HexColor("#dddddd")),("LEFTPADDING",(0,0),(-1,-1),6),("RIGHTPADDING",(0,0),(-1,-1),6),("TOPPADDING",(0,0),(-1,-1),6),("BOTTOMPADDING",(0,0),(-1,-1),6)]))
        story.extend([t, Spacer(1,12)])
    def page(): story.append(PageBreak())
    base = results[0][1]["test"]
    test = results[0][2].query("split == 'test'")
    for name, metrics, preds in results[1:]:
        other = preds.query("split == 'test'")
        assert np.array_equal(test.y.to_numpy(), other.y.to_numpy()), name
        assert np.array_equal(test.A.to_numpy(), other.A.to_numpy()), name
    v = version("cft")
    story.append(p("CLINICAL FAIRNESS REPORT", "title"))
    story.append(supplied(b.project_name, 'h'))
    para("SAMPLE / retrospective software demonstration / not for clinical decisions")
    para("Text key: medium blue = supplied configuration/context (illustrative sample entries here). Black = template explanations and computed results. Green/red = metric change direction.")
    heading("01  Audit summary")
    table(["Item", "Finding"], [
        ["Dataset", b.dataset_name], ["Evaluation cohort", f"{len(test):,} records; {int(test.y.sum()):,} positive outcomes"],
        ["Model", "Logistic regression; C=1; no probability recalibration"],
        ["Decision policy", f"Youden threshold selected on validation: {b.threshold_value:.4f}"],
        ["Scope", "Baseline only; no post-hoc intervention applied" if baseline_only else "Baseline plus five independently applied post-hoc methods"],
        ["AUROC / average precision", f"{fmt(base.get('auroc'))} / {fmt(base.get('auprc'))}"],
        ["Sensitivity / specificity", f"{fmt(base.get('recall'),True)} / {fmt(base.get('specificity'),True)}"],
        ["Sensitivity gap", fmt(base.get("eopp_gap"),True)],
    ], [145,354])
    para("Interpretation: these are held-out internal test estimates from one fixed split, not evidence of external validity or improved patient outcomes. A small fairness gap alone does not establish equity.")
    if baseline_only:
        para("Critical limitation: the current heart-failure loader retains follow-up duration ('time') as a predictor. This may convey information unavailable at an intended baseline decision. This fixture tests reporting, not a deployable admission-time mortality model.")
    else:
        para("Five strategies were prespecified to illustrate clinical trade-offs. They were not ranked or selected using test results. Each is compared independently against the same baseline; they are not a sequence of combined interventions.")
    page()
    heading("02  Dataset, purpose and evaluation")
    para("Supplied population:")
    user_para(b.target_population)
    para("Supplied source:")
    user_para(cfg["reporting"]["attestations"]["data_availability_statement"])
    context = cfg['reporting']['project']
    table(['Supplied context', 'Value'], [
        [label, supplied(', '.join(context[key]) if isinstance(context.get(key),list) else context.get(key) or 'Not supplied','small')]
        for key,label in [('intended_use','Intended use'),('intended_users','Intended users'),('clinical_setting','Setting'),('prediction_horizon','Prediction horizon'),('decision_consequence','Decision / consequences')]
    ],[145,354])
    para("Outcome: " + ("DEATH_EVENT=1: death during recorded follow-up; 0: survival during follow-up." if baseline_only else "readmitted='<30': positive; '>30' and 'NO': negative. Recorded gender is the primary grouping attribute; it is not a measure of gender identity."))
    para("Use case: an illustrative audit of risk stratification and subgroup error rates. Any enhanced follow-up or discharge support pathway is hypothetical and was not evaluated clinically.")
    page()
    heading("02  Cohort summary and evaluation design")
    train_path = ROOT / "data" / "processed" / b.dataset_name / "train.parquet"
    train_frame = pd.read_parquet(train_path)
    ntrain = len(train_frame)
    table(["Split", "Records", "Role"], [["Train",f"{ntrain:,}","Fit preprocessing and classifier"],["Validation",f"{b.n_val:,}","Fit decision threshold and each intervention"],["Test",f"{b.n_test:,}","Evaluate frozen policies"]], [90,80,329])
    para("The processed cache is used as stored; seed=42 controls experiment randomness but does not rebuild existing dataset splits. Data and prediction hashes are saved with this sample.")
    label_col = cfg['dataset']['label']
    features = train_frame.drop(columns=[label_col], errors='ignore')
    missing = int(features.isna().sum().sum())
    para(f"Training summary: {features.shape[1]} input columns including the sensitive attribute; {features.select_dtypes(include='number').shape[1]} numeric columns; {missing:,} null feature cells ({100*missing/max(features.size,1):.2f}%). Explicit source placeholders such as 'Unknown' are not counted as null. Numeric fields are median-imputed and standardised; categorical fields are imputed and one-hot encoded by the toolkit.")
    if not baseline_only:
        para("The current diabetes loader specifies patient-level splitting. Historical cache provenance is not independently validated here; review/rebuild it before making leakage-free clinical validation claims. Historical data and repeated encounters limit applicability to current practice.")
    table([f"Group ({b.sensitive_attribute})", "N", "Events", "Prevalence"], [[g,d['n'],d['events'],fmt(d['events']/d['n'],True)] for g,d in b.group_counts.items()])
    heading("03  Model specification")
    para("Scikit-learn logistic regression estimates a binary outcome probability from tabular predictors. Preprocessing is fitted on train only; the sensitive attribute is included as a feature. Hyperparameters: C=1.0, max_iter=1000. Baseline calibration: none. Youden selection balances sensitivity and specificity; it does not establish a clinical harm-benefit ratio.")
    para("Ethics, consent and governance: public-source data used for software demonstration. No new ethics approval, consent waiver, clinical endorsement or patient/public involvement is asserted. Deployment, external validation and safety review remain outstanding.")
    page()
    heading("04  Baseline performance and fairness")
    metric_names = [("AUROC","auroc"),("Average precision (AP)","auprc"),("Sensitivity","recall"),("Specificity","specificity"),("PPV / precision","precision"),("NPV","npv"),("Brier score","brier"),("Balanced accuracy","balanced_accuracy")]
    table(["Metric", "Held-out test"], [[label,fmt(base.get(key), key not in ("auroc","auprc","brier"))] for label,key in metric_names], [300,199])
    para("AP is the toolkit's reported auprc quantity. Rate changes below use percentage points (pp). Brier score measures probability error; lower is better.")
    rows=[]
    for group,df in test.groupby("A"):
        y=df.y.to_numpy(); yh=df.yhat.to_numpy()
        tp=int(((y==1)&(yh==1)).sum()); tn=int(((y==0)&(yh==0)).sum())
        rows.append([group,len(df),int(y.sum()),wilson(tp,int((y==1).sum())),wilson(tn,int((y==0).sum()))])
    table(["Group","N","Events","Sensitivity (95% CI)","Specificity (95% CI)"],rows,[65,45,50,170,169])
    from cft.metrics.utility import utility_metrics
    table(["Group", "AUROC", "AP", "PPV", "NPV"], [
        [str(g)] + [fmt(values.get(k), k in ('precision','npv')) for k in ['auroc','auprc','precision','npv']]
        for g, df in test.groupby('A')
        for values in [utility_metrics(df.y.to_numpy(), df.p.to_numpy(), df.yhat.to_numpy())]
    ])
    table(["Disparity", "Gap (max - min)"], [[label,fmt(base.get(key),True)] for label,key in [("Sensitivity / equal opportunity","eopp_gap"),("Equalized odds","eodds_gap"),("Positive decision rate / demographic parity","dp_gap"),("PPV","precision_gap")]], [340,159])
    para("Wilson 95% intervals describe binomial rate uncertainty, treating records as independent; diabetes encounters may be correlated within patient. They are illustrative, not patient-cluster-adjusted. Discrimination and gap intervals are not estimated. Undefined metrics remain not estimable; small groups require caution.")
    para(f"Gap eligibility requires at least {cfg['metrics']['min_group_n']} records per group. If fewer than two groups qualify, gaps are not estimable; a missing gap is not zero disparity.")
    extra_analyses = [a for a in b.subgroup_analyses if a.kind != 'primary']
    if extra_analyses:
        page()
        heading("04  Additional subgroup and intersectional results")
    for analysis in b.subgroup_analyses:
        if analysis.kind != "primary":
            heading("Subgroup analysis: " + analysis.attribute)
            table(["Group","N","Sensitivity","Specificity","PPV"],[[g,d.get('n'),fmt(d.get('tpr'),True),fmt(d.get('tnr'),True),fmt(d.get('precision'),True)] for g,d in analysis.groups.items()])
    if len(b.subgroup_analyses)==1:
        para("Intersectional fairness: not assessed; no additional sensitive attributes configured.")
    page()
    heading("05  Calibration and clinical consequences")
    para("No baseline probability recalibration was applied. The following reliability curves evaluate existing probabilities on held-out test data; they are not fitted calibration transformations.")
    fig,ax=plt.subplots(figsize=(7.0,3.1))
    ax.plot([0,1],[0,1], '--',color='.65',label='Ideal')
    for label,df in [("Overall",test)]+[(str(g),d) for g,d in test.groupby('A')]:
        actual,pred=calibration_curve(df.y,df.p,n_bins=6,strategy='quantile')
        ax.plot(pred,actual,marker='o',markersize=3,label=label)
    ax.set(xlabel="Predicted probability",ylabel="Observed event fraction",xlim=(0,1),ylim=(0,1))
    ax.spines[['top','right']].set_visible(False); ax.legend(fontsize=8);fig.tight_layout()
    fig.savefig(folder/'calibration.png',dpi=160);plt.close(fig)
    story.append(Image(str(folder/'calibration.png'),width=490,height=217))
    cal=b.calibration_analysis
    table(["Population","Slope (ideal 1)","Intercept (ideal 0)"],[["Overall",fmt(cal['overall'].get('slope')),fmt(cal['overall'].get('intercept'))]]+[[g,fmt(d.get('slope')),fmt(d.get('intercept'))] for g,d in cal.get('per_group',{}).items()])
    fp=int(((test.y==0)&(test.yhat==1)).sum());fn=int(((test.y==1)&(test.yhat==0)).sum())
    para(f"At the baseline policy: {fp} false positives ({1000*fp/len(test):.1f} per 1,000) and {fn} missed events ({1000*fn/len(test):.1f} per 1,000 evaluated records). These are classification errors, not measured patient harms.")
    para("Decision-curve net benefit is exploratory: no clinically justified threshold range has been supplied. A threshold pt weights each false positive by pt/(1-pt) relative to a true positive. A Youden-selected operating point does not supply that clinical judgement.")
    if not baseline_only:
        page();heading("06  Five post-hoc strategies")
        for method,(params,label,why) in METHODS.items():
            para(label + ": " + why)
            para(method)
            user_para("Configured parameters: " + json.dumps(params,sort_keys=True))
        para("All fitting uses validation data. Objectives and parameters are demonstration choices, not endorsed clinical standards. A validation floor or coverage target may fail on test. Group-aware policies require the observed grouping attribute when applied.")
        heading("Absolute test results")
        table(["Policy","Sens.","Spec.","PPV","TPR gap","Coverage"],[["Baseline" if name=='baseline' else METHODS[name][1]]+[fmt(m['test'].get(k,1 if k=='coverage' else None),True) for k in ['recall','specificity','precision','eopp_gap','coverage']] for name,m,_ in results],[139,72,72,72,72,72])
        safety_findings = []
        for name,m,_ in results[1:]:
            sensitivity = m['test'].get('recall')
            if sensitivity is not None and sensitivity < .05:
                safety_findings.append(f"SAFETY FINDING - {METHODS[name][1]}: sensitivity is {fmt(sensitivity,True)}. The small gap accompanies near-total failure to detect positive cases; this is not an acceptable fairness improvement for the illustrated follow-up use case.")
            if name == 'postproc_min_sensitivity' and sensitivity is not None and sensitivity < .9:
                safety_findings.append(f"FLOOR NOT MET ON TEST - validation target was 90%; overall test sensitivity is {fmt(sensitivity,True)}. A fitted validation constraint is not a test-set guarantee.")
        page();heading("07  Changes from baseline")
        for finding in safety_findings:
            para(finding)
        para("Signed changes are intervention minus baseline. Rate and gap changes are percentage points (pp); AP changes use its 0-1 scale. Green/red indicate favourable/adverse numerical direction only, not statistical significance or proven clinical benefit. Coverage is neutral.")
        keys=['recall','specificity','auprc','eopp_gap','brier','coverage']
        rows=[]
        for name,m,preds in results[1:]:
            cells=[METHODS[name][1]]
            for k in keys:
                delta=float(m['test'].get(k,1 if k=='coverage' else np.nan))-float(base.get(k,1 if k=='coverage' else np.nan))
                israte=k in ['recall','specificity','eopp_gap','coverage']
                label=(f"{100*delta:+.1f} pp" if israte else f"{delta:+.3f}") if np.isfinite(delta) else 'N/E'
                good=delta<0 if k in ['eopp_gap','brier'] else delta>0
                color='#333333' if k=='coverage' or abs(delta)<1e-10 else ('#236344' if good else '#963c3c')
                cells.append(Paragraph(f'<font color="{color}">{label}</font>',styles['small']))
            rows.append(cells)
        table(['Policy','Sens.','Spec.','AP','TPR gap','Brier','Coverage'],rows,[127,62,62,62,62,62,62])
        heading("Deferral and probability interpretation")
        for name,m,preds in results[1:]:
            if name=='deferral_uncertainty':
                t=preds.query("split == 'test'")
                para(f"Deferral retained {fmt(m['test'].get('coverage'),True)} of test records. Its performance measures describe retained records, so changes can reflect cohort selection. Deferred-case outcomes and downstream reviewer performance are not evaluated.")
                table(['Group','Test records','Deferred','Coverage'],[[str(g),len(d),int(d.deferred.sum()),fmt(1-d.deferred.mean(),True)] for g,d in t.groupby('A')])
        para("Threshold-only methods leave probabilities unchanged, so AUROC/AP and probability calibration remain unchanged on the same cohort. Group recalibration changes scores; deferral changes the evaluated cohort. Compare their Brier changes with this distinction in mind.")
    page();heading(("06" if baseline_only else "08") + "  Limitations, evidence and provenance")
    for text in b.warnings: para(text)
    para("Single internal split; no external or prospective validation. No clinical outcomes, workflow benefit, reviewer effectiveness, drift monitoring or deployment safety have been demonstrated. Sensitive attribute categories reflect source coding and may omit relevant populations. No adjusted gap confidence intervals or significance claims are supplied.")
    para("Missingness, selection bias, label quality and source-data governance require dataset-specific review; these sample fixtures do not resolve them. The report is evidence for review and does not certify fairness, safety or regulatory conformity.")
    table(['Framework','Role / remaining evidence'],[
        ['TRIPOD+AI (2024)','Prediction-study reporting structure; detailed computed/declared/missing evidence map saved in framework_tripod_ai.json.'],
        ['Datasheets for Datasets','Source, composition and use context; original collection and governance remain source documentation.'],
        ['DECIDE-AI','Live clinical workflow, human-AI interaction and safety evaluation not performed.'],
        ['EU AI Act','Evidence relevant to documentation, transparency and oversight; applicability and legal conformity not assessed.'],
    ],[145,354])
    table(['Supplied governance', 'Value'], [[key.replace('_',' '),supplied(value,'small')] for key,value in cfg['reporting']['attestations'].items() if value is not None],[145,354])
    page()
    heading(("07" if baseline_only else "09") + "  Provenance and references")
    table(['Provenance','Value'],[['Toolkit',f'clinical-fairness-toolkit {v}'],['Run ID',b.run_id],['Generated (UTC)',b.timestamp],['Seed / config hash',f'{b.seed} / {b.config_hash}'],['Schema',b.schema_version],['Model metadata',supplied(json.dumps(cfg['model'],sort_keys=True),'small')]], [145,354])
    para("Software: " + json.dumps(b.software,sort_keys=True))
    para("References: TRIPOD+AI, doi:10.1136/bmj-2023-078378; DECIDE-AI, doi:10.1038/s41591-022-01772-9; Datasheets for Datasets, arXiv:1803.09010; EU Regulation 2024/1689. Framework references guide report content and do not imply full checklist coverage.")
    def furniture(canvas,doc):
        canvas.saveState();canvas.setFont('ReportMono',7.5);canvas.setFillColor(colors.black)
        canvas.drawString(48,812,f'clinical-fairness-toolkit | v{v} | SAMPLE')
        canvas.line(48,804,547,804);canvas.line(48,39,547,39)
        canvas.drawString(48,27,'clinical-fairness-toolkit | '+which_label(baseline_only))
        canvas.drawRightString(547,27,f'v{v} | Page {doc.page}');canvas.restoreState()
    SimpleDocTemplate(str(folder/'report.pdf'),pagesize=A4,rightMargin=48,leftMargin=48,topMargin=55,bottomMargin=55,title=b.project_name,author='clinical-fairness-toolkit').build(story,onFirstPage=furniture,onLaterPages=furniture)
    inputs = {}
    for path in sorted((ROOT/'data'/'processed'/b.dataset_name).glob('*.parquet')):
        inputs[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted((folder/'fixture_runs').glob('*/preds.parquet')):
        inputs[str(path.relative_to(folder))]=hashlib.sha256(path.read_bytes()).hexdigest()
    (folder/'input_hashes.json').write_text(json.dumps(inputs,indent=2),encoding='utf-8')


def which_label(baseline_only):
    return 'Heart failure: baseline' if baseline_only else 'Diabetes: post-hoc comparison'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh',action='store_true')
    parser.add_argument('--sample',choices=['all','heart_failure_baseline','diabetes_posthoc'],default='all')
    args=parser.parse_args()
    # Dense tabular fits can be slower with many BLAS/OpenMP worker threads.
    with threadpool_limits(limits=2):
        for sample in (['heart_failure_baseline','diabetes_posthoc'] if args.sample=='all' else [args.sample]):
            generate(sample,args.refresh)

