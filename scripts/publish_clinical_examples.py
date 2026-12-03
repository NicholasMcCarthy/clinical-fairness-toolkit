"""Export standard public examples, never raw data, models or patient CSVs."""
from datetime import datetime,timezone
import hashlib
import html
import json
from pathlib import Path
import re
from urllib.parse import quote
import yaml
from cft import __version__
from cft.reporting.evidence import EvidenceBundle,map_evidence_to_framework
from cft.reporting.render import render_html_report

ROOT=Path(__file__).resolve().parents[1]


def portable(value):
    if isinstance(value,dict):return {portable(k) if isinstance(k,str) else k:portable(v) for k,v in value.items()}
    if isinstance(value,list):return [portable(v) for v in value]
    if isinstance(value,str):
        for root in (str(ROOT),ROOT.as_posix()):value=re.sub(re.escape(root),'.',value,flags=re.I)
        if value.startswith('.\\') or re.match(r'^(data|output|outputs|configs|examples)\\',value):value=value.replace('\\','/')
        # Machine-specific paths outside the checkout are not public provenance.
        value=re.sub(r'\b[A-Za-z]:[\\/][^\s\"\'<>]+',lambda m:'<local-path>/'+m.group().replace('\\','/').split('/')[-1],value)
    return value


def publish_reports(source,destination,*,pdf=True,reused=False):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if source==destination or destination.is_relative_to(source):raise ValueError('Public export must be outside its working run')
    destination.mkdir(parents=True,exist_ok=True);(destination/'configs').mkdir(exist_ok=True)
    manifest=json.loads((source/'reports_manifest.json').read_text(encoding='utf-8'))
    reports=[];index_rows=[]
    for row in manifest['reports']:
        folder=(source/row['config']).parent.resolve()
        if not folder.is_relative_to(source):raise ValueError('Report source must remain inside the working run')
        raw_bytes=(folder/'evidence.json').read_bytes();raw=json.loads(raw_bytes)
        resolved=portable(yaml.safe_load((folder/'resolved_config.yaml').read_text(encoding='utf-8')))
        stem=Path(row['file']).stem
        resolved.setdefault('reporting',{}).setdefault('report',{})['output_dir']=f'outputs/public_examples/{stem}'
        bundle=EvidenceBundle.from_dict(portable(raw),resolved_config=resolved)
        original_hash=bundle.config_hash
        bundle.config_hash=hashlib.sha256(json.dumps(resolved,sort_keys=True).encode()).hexdigest()
        frameworks=list(bundle.framework_evidence_maps) or ['tripod_ai']
        for framework in frameworks:bundle.framework_evidence_maps[framework]=map_evidence_to_framework(bundle,framework)
        html_name=Path(row['file']).name;target=destination/html_name
        target.write_text(render_html_report(bundle,framework_items=bundle.framework_evidence_maps[frameworks[0]],framework_id=frameworks[0]),encoding='utf-8')
        original_input=folder/'input_config.yaml'
        launch=portable(yaml.safe_load(original_input.read_text(encoding='utf-8'))) if original_input.exists() else resolved
        launch.setdefault('reporting',{}).setdefault('report',{})['output_dir']=resolved['reporting']['report']['output_dir']
        config_name=f'configs/{stem}.yaml';(destination/config_name).write_text(yaml.safe_dump(launch,sort_keys=False,allow_unicode=True),encoding='utf-8')
        record={k:portable(row[k]) for k in ('task','dataset','baseline','method_status') if k in row}
        record.update(file=html_name,config=config_name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
            source_evidence_sha256=hashlib.sha256(raw_bytes).hexdigest(),source_config_hash=original_hash,
            public_resolved_config_hash=bundle.config_hash,calculation_software=bundle.software,
            overall_metrics={m.metric:m.value for m in bundle.overall_performance},
            input_provenance=portable(bundle.task_analysis.get('provenance',{})))
        links=f'<a href="{quote(html_name)}">HTML</a> · <a href="{quote(config_name)}">Config</a>'
        if pdf:
            from cft.reporting.pdf import export_pdf
            artifact=export_pdf(target);record.update(pdf=artifact.name,pdf_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())
            links+=f' · <a href="{quote(artifact.name)}">PDF</a>'
        reports.append(record)
        index_rows.append('<tr>'+''.join('<td>'+html.escape(str(row[k]))+'</td>' for k in ('task','dataset','baseline'))+'<td>'+links+'</td></tr>')
        print('Exported '+html_name,flush=True)
    import cft.reporting.render as renderer
    publication={'cft_version':__version__,'exported_utc':datetime.now(timezone.utc).isoformat(),
        'operation':'render saved calculations; no model refitting' if reused else 'fresh calculation and standard report export',
        'renderer_sha256':hashlib.sha256(Path(renderer.__file__).read_bytes()).hexdigest(),'reports':reports}
    (destination/'manifest.json').write_text(json.dumps(publication,indent=2),encoding='utf-8')
    (destination/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CFT public examples</title><style>body{font:16px Arial;margin:2em}table{border-collapse:collapse}th,td{padding:10px;border:1px solid #bbb;text-align:left}</style><h1>Clinical Fairness Toolkit: standard examples</h1><p>Public clinical/health data. Prespecified comparison methods; incompatible methods remain recorded. Examples illustrate software behaviour, not clinical validation.</p><table><tr><th>Task</th><th>Dataset</th><th>Baseline</th><th>Files</th></tr>'+''.join(index_rows)+'</table>',encoding='utf-8')
    return publication
