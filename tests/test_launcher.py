import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class LauncherTests(unittest.TestCase):
    def test_runtime_import_from_manifest_only(self):
        root = Path(__file__).resolve().parents[1]
        files = (root/'app.yaml').read_text(encoding='utf-8').split('\nfiles:\n', 1)[1]
        with tempfile.TemporaryDirectory() as folder:
            for line in files.splitlines():
                name = line.strip().removeprefix('- ')
                if not name.startswith(('petguard/', 'config/')):
                    continue
                target = Path(folder)/name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((root/name).read_bytes())
            script = 'import sys; sys.path.insert(0, sys.argv[1]); import petguard.runtime'
            subprocess.run([sys.executable, '-IB', '-c', script, folder], check=True, timeout=10)

    def test_package_from_unrelated_working_directory(self):
        root = Path(__file__).resolve().parents[1]
        script = '''
import runpy, sys
from pathlib import Path
from unittest.mock import patch
root = Path(sys.argv[1])
sys.path.insert(0, str(root))
with patch('petguard.runtime.start') as start:
    runpy.run_path(str(root/'main.py'), run_name='__main__')
    start.assert_called_once_with()
from petguard import paths, i18n
assert paths.ROOT == root
assert i18n.tr('settings')
assert 'maix' not in sys.modules
'''
        subprocess.run([sys.executable, '-IB', '-c', script, str(root)],
                       cwd=os.path.abspath(os.sep), check=True, timeout=10)