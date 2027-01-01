import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from petguard import config, paths, runtime, setup_key, ui


class SetupTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        for change in (patch.multiple(paths, DATA=root/'data', ROOT=root), patch.dict(os.environ, {}, clear=True)):
            change.start()
            self.addCleanup(change.stop)

    def test_setup_unblocks_confirmed_zone(self):
        def control():
            issue = runtime.guard_blocker(object(), config.load_key(), ('prompt', {}), 'checkConfig')
            return ui.device_controls(True, False, False, False, False, not issue, issue)[1]
        self.assertEqual(control(), (ui.tr('guardKeyMissing'), 'disabled', None))
        with patch.object(setup_key, 'getpass', return_value='dummy'), patch('builtins.print') as output:
            setup_key.main()
            self.assertNotIn('dummy', str(output.call_args_list))
        self.assertEqual(config.load_key(), 'dummy')
        self.assertEqual((paths.DATA/'.env').stat().st_mode & 0o777, 0o600)
        self.assertEqual(control(), (ui.tr('start'), 'primary', 'toggle'))

    def test_preserve_settings_and_declined_replacement(self):
        paths.DATA.mkdir()
        target = paths.DATA/'.env'
        target.write_text('OTHER=value\nPET_GUARD_API_KEY=old\n')
        with patch('builtins.input', return_value='n'):
            setup_key.main()
        self.assertEqual(config.load_key(), 'old')
        with patch('builtins.input', return_value='y'), patch.object(setup_key,'getpass',return_value='new'):
            setup_key.main()
        self.assertEqual(target.read_text(), 'OTHER=value\nPET_GUARD_API_KEY=new\n')

    def test_invalid_input_not_saved(self):
        for value in ('', 'Bearer abc', 'a\nb'):
            with patch.object(setup_key, 'getpass', return_value=value), self.assertRaises(SystemExit):
                setup_key.main()
        self.assertFalse((paths.DATA/'.env').exists())

    def test_other_blockers(self):
        with self.assertRaises(config.InvalidProfiles):
            config.identity_config()
        self.assertEqual(runtime.guard_blocker(None,'key',None,'checkConfig'), 'guardModelMissing')
        for reason in ('guardProfilesInvalid', 'checkConfig'):
            self.assertEqual(runtime.guard_blocker(object(),'key',None,reason), reason)
            self.assertEqual(ui.device_controls(True,False,False,False,False,False,reason)[1],
                             (ui.tr(reason),'disabled',None))