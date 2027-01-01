import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from petguard import hardware, paths


class ReservationTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.busy, self.old = root/'busy', root/'legacy'
        stack.enter_context(patch.multiple(hardware, BUSY=self.busy, BUSY_OWNER=self.old))
        stack.enter_context(patch.object(paths, 'DATA', root/'data'))
        self.receipt = paths.DATA/'busy.owner'

    def test_exit_stack_and_interrupt_release(self):
        for interrupt in (False, True):
            try:
                with ExitStack() as resources:
                    resources.enter_context(hardware._busy_marker())
                    with self.assertRaises(RuntimeError), hardware._busy_marker():
                        self.fail('second launch succeeded')
                    self.assertEqual(self.busy.read_text(), str(os.getpid()))
                    if interrupt:
                        raise SystemExit(2)
            except SystemExit:
                self.assertTrue(interrupt)
            self.assertFalse(self.busy.exists())
            self.assertFalse(self.receipt.exists())

    def test_forced_exit_and_relaunch_without_tmp(self):
        script = '''
import os, sys
from pathlib import Path
from petguard import hardware, paths
hardware.BUSY, hardware.BUSY_OWNER, paths.DATA = map(Path, sys.argv[1:])
with hardware._busy_marker():
    os._exit(0)
'''
        subprocess.run([sys.executable, '-B', '-c', script, self.busy, self.old, paths.DATA],
                       cwd=paths.ROOT, check=True, timeout=10)
        self.assertTrue(self.busy.exists())
        self.assertTrue(self.receipt.exists())
        with hardware._busy_marker():
            self.assertEqual(self.busy.read_text(), str(os.getpid()))
        self.assertFalse(self.busy.exists())

    def test_legacy_requires_both_files_and_dead_pid(self):
        self.busy.write_text('3026')
        with patch.object(hardware.os, 'kill', side_effect=ProcessLookupError):
            for owner in (None, '999', 'invalid'):
                if owner:
                    self.old.write_text(owner)
                with self.assertRaises(RuntimeError), hardware._busy_marker():
                    self.fail('unverified marker removed')
                self.assertEqual(self.busy.read_text(), '3026')
            self.old.write_text('3026')
            with hardware._busy_marker():
                self.assertFalse(self.old.exists())
        self.assertFalse(self.busy.exists())

    def test_live_or_reused_pid_blocks_recovery(self):
        self.busy.write_text(str(os.getpid()))
        self.old.write_bytes(self.busy.read_bytes())
        with self.assertRaises(RuntimeError), hardware._busy_marker():
            self.fail('live marker removed')
        self.assertTrue(self.busy.exists())

    def test_replaced_marker_with_same_pid_survives_cleanup(self):
        with hardware._busy_marker():
            self.busy.rename(self.busy.with_suffix('.old'))
            self.busy.write_text(str(os.getpid()))
        self.assertTrue(self.busy.exists())