"""Validate generated clinical PDF fixtures. Requires pypdf (QA only)."""
import json
from pathlib import Path
from pypdf import PdfReader
import pdfplumber

root = Path(__file__).resolve().parents[1] / 'output/pdf/clinical_samples'
for name, method_count in [('heart_failure_baseline', 1), ('diabetes_posthoc', 6)]:
    folder = root / name
    manifest = json.loads((folder / 'sample_manifest.json').read_text())
    assert len(manifest['methods']) == method_count
    reader = PdfReader(folder / 'report.pdf')
    texts = [p.extract_text() for p in reader.pages]
    assert all('clinical-fairness-toolkit' in t and f'Page {i+1}' in t for i,t in enumerate(texts))
    text = '\n'.join(texts)
    for required in ['Audit summary', 'Dataset, purpose', 'Baseline performance', 'Calibration and clinical', 'Limitations, evidence']:
        assert required in text, (name, required)
    assert 'Not estimable' in text or name == 'diabetes_posthoc'
    assert 'no probability recalibration' in text
    assert ('Five post-hoc strategies' in text) == (method_count == 6)
    for method in manifest['methods']:
        metrics = json.loads((folder / 'fixture_runs' / method / 'metrics.json').read_text())
        assert metrics['method'] == method
        assert not any(v for k,v in metrics['test'].items() if 'skipped' in k)
    assert len(text) > 7000
    with pdfplumber.open(folder / 'report.pdf') as pdf:
        chars = [c for page in pdf.pages for c in page.chars]
        assert any('Consolas' in c['fontname'] for c in chars), 'Modern font not embedded'
        blue = [c for c in chars if isinstance(c.get('non_stroking_color'), (list,tuple))
                and len(c['non_stroking_color']) == 3
                and all(abs(a-b) < .002 for a,b in zip(c['non_stroking_color'], (36/255,99/255,166/255)))]
        assert len(blue) > 100, 'Supplied text not marked blue'
        assert not [c for c in chars if c['x0'] < 46 or c['x1'] > 550], 'Text exceeds margins'
    print(f'{name}: {len(reader.pages)} pages, {method_count} executed methods; content checks passed')
