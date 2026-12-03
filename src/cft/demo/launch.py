"""Installed cft-app entry point."""
from pathlib import Path
import subprocess
import sys


def main():
    raise SystemExit(subprocess.call([sys.executable, '-m', 'streamlit', 'run',
                                      str(Path(__file__).with_name('app.py')), '--server.address','127.0.0.1', *sys.argv[1:]]))
