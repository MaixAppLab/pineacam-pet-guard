import unittest
import sys
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

import main


def box(x, y=100):
    return dict(x=x, y=y, w=80, h=80, label='dog', score=.92)


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.guard = main.Guard({'a': ['no', 'good'], 'b': ['no2', 'good2']})
        self.now = 0

    def frames(self, *boxes, count=3):
        for _ in range(count):
            self.now += .1
            self.visible = self.guard.update(boxes, self.now, (100, 100, 500, 400))
        return self.visible

    def cue(self):
        cue = self.guard.cue(self.visible, self.now)
        if cue:
            self.guard.audio_finished(True, self.now)
        return cue

    def confirm(self, pet, name):
        for _ in range(2):
            self.assertTrue(self.guard.accept(pet, pet.visit, self.now, self.now, name, True))

    def test_multiple_pets_and_reordered_boxes(self):
        a, b, cat = self.frames(box(100), box(380), box(250))
        self.confirm(cat, 'cat')
        self.assertIsNone(self.cue())
        self.confirm(a, 'a')
        self.confirm(b, 'b')
        self.assertEqual(self.cue(), ('a', 'no'))
        self.assertEqual(self.cue(), ('b', 'no2'))
        self.assertIsNone(self.cue())
        self.frames(box(410), box(250), box(70))
        self.frames(box(440), box(250), box(40))
        self.frames(box(470), box(250), box(10))
        self.assertEqual(self.cue(), ('a', 'good'))
        self.assertIsNone(self.cue())
        self.frames(box(500), box(250), box(10))
        self.frames(box(530), box(250), box(10))
        self.assertEqual(self.cue(), ('b', 'good2'))

    def test_lost_is_not_exit(self):
        p, = self.frames(box(180))
        self.confirm(p, 'a')
        self.assertTrue(self.cue())
        self.frames(count=12)
        self.assertIsNone(self.cue())
        self.assertFalse(self.guard.accept(p, p.visit, 0, self.now, 'a', True))

    def test_partial_entry_and_full_clear_exit(self):
        p, = self.frames(box(21))  # Only one pixel overlaps the left edge.
        self.confirm(p, 'a')
        self.assertTrue(p.inside)
        self.assertEqual(self.cue(), ('a', 'no'))
        self.frames(box(20))  # Touching the edge remains inside the exit margin.
        self.assertIsNone(self.cue())
        self.frames(box(11), count=2)
        self.assertIsNone(self.cue())
        self.frames(box(11), count=1)
        self.assertEqual(self.cue(), ('a', 'good'))
        self.assertIsNone(self.cue())

    def test_exit_reidentified_after_track_loss(self):
        p, = self.frames(box(180))
        self.confirm(p, 'a')
        self.assertEqual(self.cue(), ('a', 'no'))
        self.frames(count=12)
        self.assertIsNone(self.cue())
        replacement, = self.frames(box(10))
        self.assertIsNot(replacement, p)
        self.assertEqual(self.guard.candidates(self.visible, self.now), [replacement])
        self.guard.accept(replacement, 0, self.now, self.now, 'a', True)
        self.assertIsNone(self.cue())
        self.guard.accept(replacement, 0, self.now, self.now, 'a', True)
        self.assertEqual(self.cue(), ('a', 'good'))

    def test_pending_praise_does_not_expire(self):
        self.guard.awaiting_exit['a'] = .1
        replacement, = self.frames(box(10))
        replacement.name = 'a'
        self.assertEqual(self.cue(), ('a', 'good'))

    def test_session_reset_clears_pending_audio(self):
        pet, = self.frames(box(180))
        self.confirm(pet, 'a')
        self.assertEqual(self.guard.cue(self.visible, self.now), ('a', 'no'))
        self.assertIsNone(self.guard.cue(self.visible, self.now))
        self.guard.audio_finished(False, self.now)
        self.assertNotIn('a', self.guard.awaiting_exit)
        self.now += 2
        self.frames(box(180))
        pet, = self.visible
        self.confirm(pet, 'a')
        self.assertEqual(self.cue(), ('a', 'no'))
        self.assertIsNone(self.cue())
        self.guard.reset_session()
        self.assertFalse(self.guard.awaiting_exit)
        self.guard.audio_finished(True, self.now)  # Late completion cannot restore state.
        self.assertFalse(self.guard.awaiting_exit)
        self.assertFalse(main.Guard(self.guard.sounds).awaiting_exit)

    def test_disappearance_requires_time_and_frames(self):
        pet, = self.frames(box(180))
        self.confirm(pet, 'a')
        self.cue()
        self.frames(count=20)
        self.assertIsNone(self.cue())
        self.frames(box(180))  # Unknown replacement blocks absence.
        self.frames(count=30)
        self.assertIsNone(self.cue())
        self.frames(count=2)
        self.assertEqual(self.cue(), ('a', 'good'))
        self.assertIsNone(self.cue())

    def test_camera_stall_does_not_count_as_absence(self):
        pet, = self.frames(box(180))
        self.confirm(pet, 'a')
        self.cue()
        self.frames(count=10)
        self.now += 10
        self.frames(count=1)
        self.assertIsNone(self.cue())
        self.frames(count=31)
        self.assertEqual(self.cue(), ('a', 'good'))

    def test_unlimited_attempts_refresh_and_error_backoff(self):
        pet, = self.frames(box(180))
        pet.attempts = 100
        self.assertIn(pet, self.guard.candidates(self.visible, self.now))
        self.confirm(pet, 'a')
        self.assertFalse(self.guard.candidates(self.visible, self.now))
        self.now += 6
        self.assertIn(pet, self.guard.candidates(self.visible, self.now))
        self.guard.api_outcome('HTTP 429', self.now)
        self.assertFalse(self.guard.candidates(self.visible, self.now))
        self.guard.api_outcome('', self.now)
        self.assertIn(pet, self.guard.candidates(self.visible, self.now))

    def test_fast_entry_and_reentry_after_praise(self):
        self.guard.entry_frames = 1
        p, = self.frames(box(10))
        self.guard.approach = (0,0,600,480)
        self.frames(box(10))
        self.confirm(p, 'a')
        self.frames(box(21), count=1)
        self.assertEqual(self.cue(), ('a', 'no'))
        self.frames(box(10))
        self.assertEqual(self.cue(), ('a', 'good'))
        self.assertNotIn('a', self.guard.cooldown)
        self.confirm(p, 'a')
        self.frames(box(21), count=1)
        self.assertEqual(self.cue(), ('a', 'no'))

    def test_conflicting_identity_revokes_old_name(self):
        p, = self.frames(box(180))
        self.confirm(p, 'a')
        self.guard.accept(p, p.visit, self.now, self.now, 'b', True)
        self.assertEqual(p.name, 'unknown')
        self.assertIsNone(self.cue())

    def test_praise_retry_budget(self):
        self.guard.awaiting_exit['a'] = 60
        p, = self.frames(box(10))
        p.attempts = 4
        self.assertEqual(self.guard.candidates(self.visible, self.now), [p])
        self.confirm(p, 'a')
        self.assertEqual(self.cue(), ('a', 'good'))

    def test_conflict_stale_and_crossing(self):
        p, = self.frames(box(180))
        for name in ('a', 'b'):
            self.guard.accept(p, p.visit, 0, self.now, name, True)
            self.assertIsNone(self.cue())
        self.assertFalse(self.guard.accept(p, p.visit, -20, self.now, 'b', True))
        self.assertFalse(self.frames(box(180), box(190)))
        self.assertIsNone(self.cue())

    def test_reply_during_detection_gap(self):
        pet, = self.frames(box(180))
        visit, sent = pet.visit, self.now
        self.frames(count=1)
        self.assertTrue(self.guard.accept(pet, visit, sent, self.now, 'a', True))
        self.assertIsNone(self.cue())
        self.frames(box(180), count=1)
        self.frames(count=1)
        self.assertTrue(self.guard.accept(pet, visit, sent, self.now, 'a', True))
        self.assertIsNone(self.cue())
        self.frames(box(180), count=1)
        self.assertEqual(self.cue(), ('a', 'no'))

    def test_boundary_flicker_does_not_reset_budget(self):
        pet, = self.frames(box(30))
        pet.attempts = 3
        self.frames(box(10))
        self.frames(box(30))
        self.assertEqual(pet.attempts, 2)
        pet.attempts = 3
        self.frames(box(10))
        self.frames(box(30))
        self.assertEqual(pet.attempts, 2)

    def test_assets(self):
        with patch.object(main, 'DATA', Path(__file__).parent):
            (prompt, names), zone, sounds, volume, margin, policy = main.identity_config()
        self.assertNotIn('allowed', prompt)
        self.assertNotIn('enter_wav', prompt)
        for pair in sounds.values():
            for path in pair:
                self.assertTrue(any(main.wav_pcm(path)))

    def test_early_identity_warns_only_at_entry(self):
        self.guard.approach = (0, 0, 600, 480)
        pet, = self.frames(box(10))
        self.assertEqual(self.guard.candidates(self.visible, self.now), [pet])
        self.confirm(pet, 'a')
        self.assertIsNone(self.cue())
        self.frames(box(30), count=2)
        self.assertIsNone(self.cue())
        self.frames(box(30), count=1)
        self.assertFalse(self.guard.candidates(self.visible, self.now))
        self.assertEqual(self.cue(), ('a', 'no'))
        self.frames(box(10))
        self.assertEqual(self.cue(), ('a', 'good'))
        self.assertFalse(self.guard.accept(pet, 0, self.now, self.now, 'a', True))

    def test_request_across_boundary(self):
        self.guard.approach = (0, 0, 600, 480)
        pet, = self.frames(box(10))
        self.guard.accept(pet, 0, self.now, self.now, 'a', True)
        sent = self.now
        self.frames(box(30))
        self.assertIsNone(self.cue())
        self.assertTrue(self.guard.accept(pet, 0, sent, self.now, 'a', True))
        self.assertEqual(self.cue(), ('a', 'no'))

    def test_early_evidence_expires(self):
        self.guard.approach = (0, 0, 600, 480)
        pet, = self.frames(box(10))
        self.confirm(pet, 'a')
        self.frames(box(10), count=130)
        self.frames(box(30))
        self.assertIsNone(self.cue())

    def test_transient_driver_failure(self):
        io = main.HardwareIO()
        read = MagicMock(side_effect=[RuntimeError('buffer empty'), OSError(), 'frame'])
        self.assertIsNone(io.call('camera', read))
        self.assertIsNone(io.call('camera', read))
        self.assertEqual(io.call('camera', read), 'frame')
        self.assertFalse(io.failures)

    def manual_loop(self, boxes, times, finish_at=None, replies=None):
        hw = MagicMock()
        screen = hw.display.Display.return_value
        screen.width.return_value, screen.height.return_value = 640, 480
        hw.app.need_exit.side_effect = [False] * len(times) + [True]
        hw.touchscreen.TouchScreen.return_value.read.side_effect = [(310, 440, i%2 == 0) for i in range(len(times))]
        detector = MagicMock(error='')
        detector.model.input_width.return_value = 640
        detector.model.input_height.return_value = 480
        pool = MagicMock()
        submit = pool.__enter__.return_value.submit
        future = Future()
        submit.return_value = future
        if replies:
            def reply(fn, jpeg, *_):
                result = Future()
                result.set_result((replies, ''))
                return result
            submit.side_effect = reply
        def detect(frame):
            if detector.detect.call_count == finish_at:
                future.set_exception(RuntimeError('worker failed'))
            return [] if replies and detector.detect.call_count > 1 else boxes
        detector.detect.side_effect = detect
        with patch.dict(sys.modules, maix=hw), patch.object(main, '_busy_marker', nullcontext), \
                patch.object(main, 'load_key', return_value='dummy'), patch.object(main, 'time') as clock, \
                patch.object(main, 'LocalDetector', return_value=detector), patch.object(main, 'snapshot') as crop, \
                patch.object(main, 'ThreadPoolExecutor', return_value=pool), patch.object(main, 'overlay') as ui:
            clock.monotonic.side_effect = [0, *times, times[-1]+1]
            clock.perf_counter.return_value = 0.0
            crop.return_value = b'full frame'
            main.run()
            self.assertEqual(crop.call_count, submit.call_count)
            if replies:
                self.assertEqual(crop.call_count, 1)
                self.assertEqual(ui.call_args.args[2], '快照: dog-one | dog-two')
                hw.audio.Player.assert_not_called()
            return submit.call_count, [c.args[-1] for c in ui.call_args_list]

    def test_same_frame_after_both_tracks_lost(self):
        replies = [('dog-one', 'ok', [220,290]), ('dog-two', 'ok', [610,290])]
        self.manual_loop([box(100), box(350)], [0, 1], replies=replies)
        self.manual_loop([box(100), box(110)], [0, 1], replies=replies)

    def test_scene(self):
        frame = MagicMock()
        frame.to_jpeg.return_value.to_bytes.return_value = b'full'
        self.assertEqual(main.snapshot(frame), b'full')
        frame.crop.assert_not_called()
        raw = '{"pets":[{"name":"a","species":"dog","confidence":0.95,"center_1000":[220,290]}]}'
        results, _ = main.parse_identity(raw, {'a':'dog'})
        self.assertEqual(main.match_scene(results, [box(350), box(100)], 640, 480), {1:'a'})
        self.assertEqual(main.match_scene(results*2, [box(100)], 640, 480), {0:'unknown'})
        self.assertEqual(main.match_scene(results, [box(100),box(110)], 640, 480), {0:'unknown',1:'unknown'})
        self.assertRaises(ValueError, main.parse_identity, raw, {'a':'cat'})

    def test_taps_do_not_extend_search(self):
        calls, labels = self.manual_loop([], [0,.2,.4,.6,1.9,2.1,2.3])
        self.assertEqual(calls, 0)
        self.assertEqual(labels[0], '寻找中')
        self.assertEqual(labels[-1], '请稍候')

    def test_duplicate_taps_and_worker_failure(self):
        calls, labels = self.manual_loop([box(100)], [0,.3,.6,.9,1.2,1.5,1.8,2.9], 6)
        self.assertEqual(calls, 1)
        self.assertIn('识别中 1s', labels)
        self.assertIn('请稍候', labels)
        self.assertEqual(labels[-1], '识别宠物')

    def test_guard_loop(self):
        hw = MagicMock()
        screen = hw.display.Display.return_value
        screen.width.return_value, screen.height.return_value = 640, 480
        hw.app.need_exit.side_effect = [False] * 28 + [True]
        hw.touchscreen.TouchScreen.return_value.read.side_effect = [(515, 440, True)] + [(0, 0, False)] * 27
        detector = MagicMock(error='')
        detector.model.input_width.return_value = 640
        detector.model.input_height.return_value = 480
        detector.detect.side_effect = [[box(x), box(350)] for x in [160]*16+[130]+[100]+[70]+[40]+[10]*8]
        pool = MagicMock()
        def submit(fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future
        pool.__enter__.return_value.submit.side_effect = submit
        with patch.dict(sys.modules, maix=hw), patch.object(main, '_busy_marker', nullcontext), \
                patch.object(main, 'load_key', return_value='dummy'), patch.object(main, 'time') as clock, \
                patch.object(main, 'LocalDetector', return_value=detector), patch.object(main, 'snapshot') as crop, \
                patch.object(main, 'ThreadPoolExecutor', return_value=pool), patch.object(main, 'identify') as api, \
                patch.object(main, 'play_audio', return_value=True) as audio, \
                patch.object(main, 'wav_pcm', return_value=b'pcm'), \
                patch.object(main, 'identity_config', return_value=(
                    ('prompt', {'cat-1':'cat','dog-1':'dog','dog-2':'dog'}), (0.25,.35,.75,.82),
                    {'dog-1':[Path('unauthorized_entry.wav'),Path('approved_exit.wav')]},
                    35, 1, dict(warning_margin=.03,entry_frames=1,exit_frames=3,
                                retry_seconds=.5,identity_refresh_seconds=5,
                                disappearance_seconds=3,disappearance_frames=8))):
            clock.monotonic.side_effect = [i * .4 for i in range(30)]
            clock.perf_counter.return_value = 0.0
            crop.return_value = b'full'
            api.return_value = ([('cat-1','ok',[610,290]), ('dog-1','ok',[312,290])], '')
            main.run()
            self.assertGreaterEqual(api.call_count, 2)  # Periodic refresh remains active.
            self.assertEqual([c.args[1].name for c in audio.call_args_list], ['unauthorized_entry.wav', 'approved_exit.wav'])
            self.assertEqual(screen.show.call_count, 28)