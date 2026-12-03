"""Build hook: ship repository defaults from their single canonical source."""
from pathlib import Path
import shutil
from setuptools import setup
from setuptools.command.build_py import build_py


class BuildPy(build_py):
    def run(self):
        super().run()
        source = Path(__file__).parent / 'configs'
        target = Path(self.build_lib) / 'cft' / '_defaults' / 'configs'
        for folder in ('tasks', 'benchmarks', 'datasets', 'comparisons'):
            for path in (source / folder).rglob('*.yaml'):
                destination = target / path.relative_to(source)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)


setup(cmdclass={'build_py': BuildPy})
