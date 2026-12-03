"""Run standard native clinical examples and export their requested HTML names."""
import argparse
import csv
from collections import Counter
import hashlib
import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import quote
import yaml
from cft.posthoc.catalog import native_methods
from cft.posthoc.binary_external import BINARY_COMPARISONS

ROOT = Path(__file__).resolve().parents[1]


def write_tuning_summary(out):
    """Summarise recorded inner-search results; never rank by outer test results."""
    records=[]
    for report in json.loads((out/'reports_manifest.json').read_text(encoding='utf-8'))['reports']:
        search_path=(out/report['config']).parent/'model_search.json'
        search=json.loads(search_path.read_text(encoding='utf-8'))
        assert search['recorded_by']=='cft.runtime.model_selection'
        original=search['candidate_results'][0].get('score')
        selected=search['candidate_results'][search['selected_candidate']]['score']
        records.append({'task':report['task'],'dataset':report['dataset'],'model':report['baseline'],
            'objective':search['objective'],'selected_candidate':search['selected_candidate'],
            'candidates':len(search['candidate_results']),'original_inner_score':original,'selected_inner_score':selected,
            'inner_improvement':None if original is None else (selected-original)*(-1 if search['direction']=='minimise' else 1),
            'selected_params':json.dumps(search['selected_params'],sort_keys=True),
            'grouped_inner':search['grouped'],'weighted':search['weighted'],
            'report':report['file'],'search':search_path.relative_to(out).as_posix()})
    with (out/'model_search_summary.csv').open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (out/'model_search_summary.json').write_text(json.dumps(records,indent=2),encoding='utf-8')
    index=out/'index.html';text=index.read_text(encoding='utf-8')
    text=text.split('<!-- model-search-summary -->')[0]
    rows=[]
    for row in records:
        rows.append('<tr>'+''.join('<td>'+html.escape(str(row[k]))+'</td>' for k in ('task','dataset','model','objective','selected_params'))+
                    '<td>'+f"{row['selected_inner_score']:.4f}"+'</td><td><a href="'+quote(row['search'])+'">Candidate results</a></td></tr>')
    index.write_text(text+'<!-- model-search-summary --><h2>Training-only parameter search</h2>'+
        '<p>One inner holdout; three settings per dataset/model. <a href="model_search_summary.csv">Tuning summary CSV</a></p>'+
        '<table><tr><th>Task</th><th>Dataset</th><th>Model</th><th>Objective</th><th>Selected parameters</th><th>Inner score</th><th>Evidence</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
    return records


def rebuild_index(out,tasks=None,*,comparisons=True,max_interventions=13,tune=True,statuses=None):
    out=Path(out).resolve()
    tasks=tasks or [t for t in ('binary','multiclass','regression','survival') if (out/'runs'/t/'manifest.json').exists()]
    statuses=statuses or {}
    reports=[];rows=[]
    for task in tasks:
        manifest=json.loads((out/'runs'/task/'manifest.json').read_text(encoding='utf-8'))
        for entry in manifest:
            folder=out/'runs'/task/entry['id'];standard=folder/'report.html'
            if not standard.exists():continue
            filename=f"{task.upper()}_{entry['dataset'].upper()} _ {entry['model'].upper()}.html"
            target=out/filename;shutil.copyfile(standard,target)
            assert hashlib.sha256(target.read_bytes()).digest()==hashlib.sha256(standard.read_bytes()).digest()
            evidence=json.loads((folder/'evidence.json').read_text(encoding='utf-8'))
            states=evidence.get('task_analysis',{}).get('method_status',[])
            counts=Counter(r['status'] for r in states if r['method']!='baseline' and r.get('role')!='source_baseline')
            cfg=(folder/'resolved_config.yaml').relative_to(out).as_posix()
            reports.append({'file':filename,'task':task,'dataset':entry['dataset'],'baseline':entry['model'],
                            'status':entry['status'],'method_status':states,'config':cfg,
                            'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
            rows.append('<tr>'+''.join('<td>'+html.escape(str(entry[k]))+'</td>' for k in ('task','dataset','model','status'))+
                        '<td>'+html.escape(', '.join(f'{n} {s}' for s,n in counts.items()) or 'baseline only')+'</td>'+
                        '<td><a href="'+quote(filename)+'">Standard HTML</a> · <a href="'+quote(cfg)+'">Config</a></td></tr>')
    title=('Tuned clinical intervention comparisons' if tune else 'Clinical intervention comparisons') if comparisons else 'Clinical baseline reports'
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>'+title+'</title>'+
        '<style>body{font:16px Arial;margin:32px}td,th{padding:9px;border:1px solid #ccc}table{border-collapse:collapse}th{text-align:left;background:#eef2f7}</style>'+
        '<h1>'+title+'</h1><p>'+str(len(set((r['task'],r['dataset']) for r in reports)))+' clinical task/dataset configurations, prespecified models per dataset, seed 42. At most '+str(max_interventions)+' prespecified interventions per task; baseline is additional. These are selected approaches, not test-ranked winners. Source-derived context is supplied; institutional declarations remain for the analyst. '
        'All adjustments fit validation only; reports retain incompatible and failed method states.</p>'+
        '<table><tr><th>Task</th><th>Dataset</th><th>Model</th><th>Report status</th><th>Adjustment states</th><th>Files</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
    (out/'reports_manifest.json').write_text(json.dumps({'reports':reports,'comparisons':comparisons},indent=2),encoding='utf-8')
    if tune:write_tuning_summary(out)
    print(json.dumps({'reports':len(reports),'index':str(out/'index.html'),'exit_status':statuses},indent=2),flush=True)
    return reports


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--comparisons',action='store_true')
    parser.add_argument('--tasks',nargs='+',choices=['binary','multiclass','regression','survival'],default=['binary','multiclass','regression','survival'])
    parser.add_argument('--max-interventions',type=int,choices=range(1,len(BINARY_COMPARISONS)+1),default=10)
    parser.add_argument('--tune',action='store_true',help='One three-candidate inner-training holdout search per dataset/model')
    parser.add_argument('--survival-python',type=Path,default=Path(sys.executable),help='Optional separate survival interpreter; defaults to the current Python')
    parser.add_argument('--download',action='store_true',help='Prepare public survival sources; other loaders fetch their public inputs on demand')
    parser.add_argument('--reuse-evidence',action='store_true',help='Explicitly re-render/export a completed run without refitting models')
    parser.add_argument('--publish-to',type=Path,help='Export portable public HTML/config/manifest examples here')
    parser.add_argument('--pdf',action='store_true',help='Export the matching standard PDF for every report')
    args=parser.parse_args();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    config_dir=out/'configs';config_dir.mkdir(exist_ok=True)
    tasks=tuple(dict.fromkeys(args.tasks))
    if args.download and not args.reuse_evidence and ('survival' in tasks or 'binary' in tasks):
        subprocess.run([sys.executable,str(ROOT/'scripts/download_public_survival_datasets.py')],cwd=ROOT,check=True)
        support=ROOT/'data/raw/support2/support2.csv'
        if not support.exists():
            support.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/'data/raw/survival_public/support2/support2.csv',support)
    def run(task):
        matrix=yaml.safe_load((ROOT/f'configs/benchmarks/{task}.yaml').read_text(encoding='utf-8'))
        matrix['matrix']['seeds']=[42]
        if args.tune:
            matrix['base']['tuning']={'enabled':True,'rounds':1,'selection_fraction':.2}
        candidates=list(BINARY_COMPARISONS) if task=='binary' else native_methods(task)
        matrix['matrix']['methods']=['baseline']+(candidates[:args.max_interventions] if args.comparisons else [])
        matrix['output_dir']=str(out/'runs'/task)
        source='comparisons' if args.comparisons else 'datasets'
        for entry in matrix['matrix']['datasets']:
            path=ROOT/f"configs/{source}/{task}_{entry['name']}.yaml"
            entry['config']=yaml.safe_load(path.read_text(encoding='utf-8'))
            if args.tune:
                att=entry['config']['reporting'].get('attestations',{})
                att['evaluation_design']='One prespecified inner-training parameter search; refit on full outer training. Outer validation fits thresholds/interventions; test is reserved for evaluation.'
            for key in ('csv','train_csv','test_csv'):
                data=entry['config']['dataset']
                if data.get(key):data[key]=str((ROOT/data[key]).resolve())
        config=config_dir/f'{task}.yaml';config.write_text(yaml.safe_dump(matrix,sort_keys=False,allow_unicode=True),encoding='utf-8')
        python=str(args.survival_python) if task=='survival' else sys.executable
        env=dict(os.environ,PYTHONPATH=str(ROOT/'src'),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',PYTHONUNBUFFERED='1')
        command=[python,'-m','cft.cli','benchmark','--config',str(config),'--skip-existing']
        with (out/f'{task}.stdout.log').open('w',encoding='utf-8') as stdout,(out/f'{task}.stderr.log').open('w',encoding='utf-8') as stderr:
            result=subprocess.run(command,cwd=ROOT,env=env,stdout=stdout,stderr=stderr)
        print(f'{task}: exit={result.returncode}',flush=True)
        return task,result.returncode
    if args.reuse_evidence:
        statuses={task:0 for task in tasks}
    else:
        statuses=dict(run(task) for task in tasks)
    (out/'exit_status.json').write_text(json.dumps(statuses,indent=2))
    rebuild_index(out,tasks,comparisons=args.comparisons,max_interventions=args.max_interventions,tune=args.tune,statuses=statuses)
    if any(statuses.values()):raise SystemExit(1)
    for task in tasks:
        manifest=json.loads((out/'runs'/task/'manifest.json').read_text(encoding='utf-8'))
        incomplete=[r['id']+': '+r['status'] for r in manifest if r['status']!='executed']
        if incomplete:raise RuntimeError('Example suite is incomplete: '+'; '.join(incomplete))
        missing=[r['id'] for r in manifest if not (out/'runs'/task/r['id']/'report.html').is_file()]
        if missing:raise RuntimeError('Executed runs are missing standard reports: '+', '.join(missing))
    if args.publish_to:
        from publish_clinical_examples import publish_reports
        publish_reports(out,args.publish_to,pdf=args.pdf,reused=args.reuse_evidence)
    elif args.pdf:
        from cft.reporting.pdf import export_pdf
        manifest=json.loads((out/'reports_manifest.json').read_text(encoding='utf-8'))
        for row in manifest['reports']:
            target=out/row['file'];export_pdf(target);row['pdf']=target.with_suffix('.pdf').name
        (out/'reports_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')


if __name__=='__main__':main()
