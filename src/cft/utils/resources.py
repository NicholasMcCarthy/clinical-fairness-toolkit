"""Find defaults in a checkout or an installed distribution, independent of cwd."""
from pathlib import Path
import hashlib


def implementation_sha256():
    root=Path(__file__).resolve().parents[1]
    return hashlib.sha256(b''.join(p.read_bytes() for p in sorted(root.rglob('*.py')))).hexdigest()


def config_path(relative=''):
    checkout = Path(__file__).resolve().parents[3] / 'configs'
    root = checkout if (checkout / 'tasks/binary.yaml').exists() else Path(__file__).resolve().parents[1] / '_defaults/configs'
    target = root / relative
    if not target.exists():
        raise FileNotFoundError(f'Bundled configuration is unavailable: {relative}')
    return target
