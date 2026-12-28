import os
from pathlib import Path
import subprocess
import sys
import unittest


class LauncherTests(unittest.TestCase):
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