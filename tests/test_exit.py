import tempfile
import threading
import unittest
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

from petguard import runtime, ui
from petguard.statistics import Statistics


class ExitTests(unittest.TestCase):
    def test_finalize_counts_completed_audio_and_closes_session(self):
        with tempfile.TemporaryDirectory() as d:
            stats = Statistics(Path(d)/'events.jsonl')
            stats.start()
            guard = MagicMock(audio_inflight=(None,'cat','enter'))
            playback = Future(); playback.set_result(True)
            stop = threading.Event()
            runtime.finalize_session(stats,guard,stop,playback,'user exit')
            self.assertTrue(stop.is_set())
            report = stats.report()
            self.assertEqual(report['pets']['cat']['warnings'],1)
            self.assertEqual(report['sessions'][0]['status'],'completed')
            self.assertFalse(report['armed'])

    def test_finalize_does_not_count_failed_audio(self):
        stats,guard = MagicMock(),MagicMock()
        playback = Future(); playback.set_exception(RuntimeError('test'))
        runtime.finalize_session(stats,guard,threading.Event(),playback,'user exit')
        stats.cue.assert_not_called();stats.stop.assert_called_once_with('user exit')

    def run_touches(self, touches, mode='prod', dialog_error=None, pending=False, reservation=nullcontext):
        import sys
        hw = MagicMock()
        screen = hw.display.Display.return_value
        screen.width.return_value,screen.height.return_value=640,480
        hw.app.need_exit.side_effect = [False] * len(touches) + [True]
        hw.touchscreen.TouchScreen.return_value.read.side_effect = touches
        layer = screen if mode == 'dev' else screen.add_channel.return_value
        hw.err.Err.ERR_NONE = 0
        layer.show.return_value = 0
        if dialog_error is not None:
            # The first production-layer write is the armed preview.
            layer.show.side_effect = [0, dialog_error, 0, 0]
        detector=MagicMock(error='');detector.detect.return_value=[]
        detector.model.input_width.return_value=640;detector.model.input_height.return_value=480
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        policy = Path(folder.name)/'policy.json'
        original = '{"zone_defined":true,"zone":[0.25,0.35,0.75,0.82]}'
        policy.write_text(original)
        editor = runtime.ZoneEditor()
        editor.begin()
        editor.rect = (160,168,480,394)
        editor.save()
        with tempfile.TemporaryDirectory() as d, patch.dict(sys.modules,maix=hw), \
                patch.object(runtime,'_busy_marker',reservation), \
                patch.object(runtime,'lan_page',side_effect=lambda **kw:nullcontext('url')), \
                patch.object(runtime,'Statistics',return_value=Statistics(Path(d)/'events')), \
                patch.object(runtime,'load_key',return_value='dummy'), \
                patch.object(runtime,'LocalDetector',return_value=detector), \
                patch.object(runtime,'ZoneEditor',return_value=editor), \
                patch.object(runtime,'Guard') as factory, \
                patch.object(runtime,'display_mode',return_value=mode), \
                patch.object(runtime,'exit_page', wraps=ui.exit_page) as pages, \
                patch.object(runtime,'PetSettings', wraps=ui.PetSettings) as settings, \
                patch.object(runtime,'identity_config',return_value=(('prompt',{}),[.25,.35,.75,.82],{},35,.2,{'entry_frames':1,'exit_frames':3,'warning_margin':0,'retry_seconds':.5,'identity_refresh_seconds':5})):
            guard=factory.return_value;guard.tracks=[];guard.awaiting_exit={}
            guard.update.return_value=[];guard.candidates.return_value=[];guard.cue.return_value=None
            guard.request_deadline.return_value=0;guard.scene_retry=0
            if pending:
                guard.candidates.return_value = [MagicMock()]
            runtime.run()
            screen.close.assert_called_once()
            hw.camera.Camera.return_value.close.assert_called_once()
            hw.touchscreen.TouchScreen.return_value.close.assert_called_once()
            if mode == 'prod':
                layer.close.assert_called_once()
            else:
                screen.add_channel.assert_not_called()
            self.assertEqual(policy.read_text(), original)
            self.assertEqual(hw.touchscreen.TouchScreen.return_value.read.call_count, len(touches))
            report=Statistics(Path(d)/'events').report()
            return report['sessions'], guard, editor, pages, settings, layer

    def test_shutdown_trace_precedes_cleanup(self):
        with self.assertLogs('pet_guard', level='INFO') as logs:
            self.run_touches([ARM, UP, EXIT, UP, CONFIRM])
        steps = [line.split('Shutdown: ')[1] for line in logs.output if 'Shutdown: ' in line]
        self.assertIn('reason=user exit', steps[0])
        self.assertIn('network_pending=False', steps[0])
        self.assertEqual(steps[1:], ['closing '+name for name in (
            'audio worker', 'overlay', 'touchscreen', 'camera', 'display',
            'LAN server', 'hardware reservation', 'network worker')])

    def test_interrupt_releases_hardware_before_waiting_for_map(self):
        from contextlib import contextmanager
        released = threading.Event()

        @contextmanager
        def reservation():
            try:
                yield
            finally:
                released.set()

        worker_results = []

        def identify(*args):
            worker_results.append(released.wait(2))
            return [], 'No pets'

        with self.assertLogs('pet_guard', level='INFO') as logs, \
                patch.object(runtime, 'snapshot', return_value=b'jpeg'), \
                patch.object(runtime, 'identify', side_effect=identify), \
                self.assertRaises(SystemExit):
            self.run_touches([ARM, SystemExit(2)], mode='dev', pending=True, reservation=reservation)
        self.assertEqual(worker_results, [True])
        self.assertTrue(any('reason=app interrupted' in line and 'network_pending=True' in line
                            for line in logs.output))

    def test_active_guard_exit_releases_resources(self):
        for mode in ('dev', 'prod'):
            with self.subTest(mode=mode):
                sessions, _, _, pages, _, _ = self.run_touches([ARM, UP, EXIT, UP, CONFIRM], mode)
                self.assertEqual(sessions[0]['events'][-1]['reason'], 'user exit')
                self.assertEqual(pages.call_count, 2)
                self.assertTrue(pages.call_args.kwargs['waiting'])

    def test_idle_and_settings_exit_without_confirmation(self):
        for touches in ([EXIT], [SETTINGS, UP, EXIT], [SETTINGS, UP, SETTINGS, UP, EXIT]):
            with self.subTest(touches=touches):
                sessions, guard, _, pages, settings, _ = self.run_touches(touches)
                self.assertFalse(sessions)
                self.assertEqual(settings.call_count, int(SETTINGS in touches))
                self.assertEqual(guard.update.call_count, 2 if len(touches) == 5 else 0)
                self.assertEqual(pages.call_count, 1)
                self.assertTrue(pages.call_args.kwargs['waiting'])

    def test_guard_runs_behind_modal_and_stay_does_not_disarm(self):
        # Sliding from Exit onto Confirm, tapping Settings, and sliding
        # from Stay onto Stop must not trigger any underlying actions.
        touches = [ARM, UP, EXIT, CONFIRM, UP, SETTINGS, UP, STAY, ARM, UP, EXIT, UP, CONFIRM]
        for mode in ('dev', 'prod'):
            with self.subTest(mode=mode):
                sessions, guard, _, pages, settings, layer = self.run_touches(touches, mode)
                settings.assert_not_called()
                self.assertEqual(len(sessions), 1)
                self.assertEqual(sessions[0]['events'][-1]['reason'], 'user exit')
                self.assertEqual(guard.cue.call_count, len(touches)-1)
                self.assertEqual(pages.call_count, 3)
                self.assertEqual(layer.show.call_count, 8 if mode == 'dev' else 5)

    def test_stay_preserves_draft_and_exit_never_saves_it(self):
        touches = [(100,450,True), UP, (120,100,True), (350,250,True), UP,
                   EXIT, UP, STAY, STAY, (280,390,True), UP, EXIT, UP, CONFIRM]
        for mode in ('dev', 'prod'):
            with self.subTest(mode=mode):
                sessions, _, editor, pages, _, _ = self.run_touches(touches, mode)
                self.assertFalse(sessions)
                self.assertEqual(editor.rect, (120,100,350,250))
                self.assertEqual(pages.call_args_list[1].args[2:], (False, True))
                self.assertTrue(pages.call_args.kwargs['waiting'])

    def test_system_exit_during_confirmation_is_not_a_user_exit(self):
        sessions, _, _, pages, _, _ = self.run_touches([ARM, UP, EXIT, UP])
        self.assertEqual(sessions[0]['events'][-1]['reason'], 'app exiting')
        self.assertEqual(pages.call_count, 1)

    def test_failed_confirmation_display_does_not_accept_blind_exit(self):
        for error in (RuntimeError('temporary display failure'), 1):
            with self.subTest(error=error):
                sessions, _, _, pages, _, _ = self.run_touches([ARM, UP, EXIT, UP, CONFIRM], dialog_error=error)
                self.assertEqual(sessions[0]['events'][-1]['reason'], 'app exiting')
                self.assertEqual(pages.call_count, 1)


UP = (0, 0, False)
ARM = (500, 450, True)
EXIT = (45, 20, True)
SETTINGS = (560, 20, True)
STAY = (130, 330, True)
CONFIRM = (440, 330, True)