"""Refresh standard HTML from saved evidence without fitting or recalculating.

Original evidence/configs/predictions remain byte-identical. Rendering metadata
is separate from the original calculation's provenance and software version.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import yaml
from cft.reporting.evidence import EvidenceBundle
from cft.reporting.render import render_html_report


def refresh(root):
    root=Path(root).resolve();records=[]
    for evidence_path in sorted(root.rglob('evidence.json')):
        original=evidence_path.read_bytes();raw=json.loads(original)
        config_path=evidence_path.with_name('resolved_config.yaml')
        cfg=yaml.safe_load(config_path.read_text(encoding='utf-8')) if config_path.exists() else {}
        bundle=EvidenceBundle.from_dict(raw,resolved_config=cfg)
        # Round-trip every existing evidence field before changing presentation.
        reconstructed=bundle.to_dict()
        assert all(reconstructed.get(k)==v for k,v in raw.items()),f'Evidence round-trip mismatch: {evidence_path}'
        framework=next(iter(bundle.framework_evidence_maps),'tripod_ai')
        target=evidence_path.with_name('report.html')
        old=target.read_text(encoding='utf-8') if target.exists() else ''
        updated=render_html_report(bundle,framework_items=bundle.framework_evidence_maps.get(framework,[]),framework_id=framework)
        target.write_text(updated,encoding='utf-8')
        assert evidence_path.read_bytes()==original
        records.append({'report':str(target.relative_to(root)),
            'evidence_sha256':hashlib.sha256(original).hexdigest(),
            'html_sha256':hashlib.sha256(target.read_bytes()).hexdigest(),
            'characters_before':len(old),'characters_after':len(updated)})
    manifest_path=root/'reports_manifest.json'
    if manifest_path.exists():
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        rows=manifest['reports'] if isinstance(manifest,dict) else manifest
        for row in rows:
            source=(root/row['config']).parent/'report.html'
            target=(root/row['file']).resolve()
            if not target.is_relative_to(root) or not source.resolve().is_relative_to(root):
                raise ValueError('Report manifest paths must stay inside their report root')
            shutil.copyfile(source,target)
            row['sha256']=hashlib.sha256(target.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    import cft.reporting.render as renderer
    import cft.reporting.notes as notes
    import cft.reporting.plots as plots
    (root/'presentation_refresh.json').write_text(json.dumps({'operation':'presentation only; no recalculation',
        'renderer_sha256':hashlib.sha256(Path(renderer.__file__).read_bytes()).hexdigest(),
        'note_catalogue_sha256':hashlib.sha256(Path(notes.__file__).read_bytes()).hexdigest(),
        'plotting_sha256':hashlib.sha256(Path(plots.__file__).read_bytes()).hexdigest(),
        'reports':records},indent=2),encoding='utf-8')
    print(f'{root.name}: refreshed {len(records)} standard reports; evidence unchanged',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--roots',type=Path,nargs='+',required=True)
    for folder in parser.parse_args().roots:refresh(folder)
