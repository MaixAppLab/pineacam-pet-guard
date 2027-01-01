import unittest
import sys
import json
import tempfile
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import MagicMock, patch

from petguard import audio as audio_module, config, guard, hardware, paths, profiles, runtime, tracking, ui, vision, zones


def box(x, y=100):
    return dict(x=x, y=y, w=80, h=80, label='dog', score=.92)


class PolicyTrackerDouble:
    """Deterministic host policy fixture, NOT a ByteTrack implementation."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.boxes = {}
        self.serial = 0
        self.tick = 0

    def update(self, boxes):
        self.tick += 1
        old = {n:b for n,(b,t) in self.boxes.items() if self.tick-t < 10}
        used = set()
        assigned = []
        for i,b in enumerate(boxes):
            matches = [(tracking.overlap(b,p), n) for n,p in old.items() if n not in used]
            score,n = max(matches, default=(0,0))
            if score < .15:
                self.serial += 1
                n = self.serial
            used.add(n)
            self.boxes[n] = b,self.tick
            assigned.append((n,i))
        return assigned


class SettingsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        directory = patch.object(paths, 'DATA', self.root/'persistent')
        directory.start(); self.addCleanup(directory.stop)
        cfg = self.root / 'config'
        cfg.mkdir()
        self.data = {'other': 1, 'pets': [dict(name='A',species='cat',size='small',colors=['white'],
                      description='White coat',allowed=True), dict(name='B',allowed=True)]}
        (cfg/'pets.json').write_text(json.dumps(self.data))
        self.page = ui.PetSettings(self.root)

    def test_edit_active_profile_and_live_permissions(self):
        sounds = {}
        with patch.object(ui, 'wav_pcm',return_value=b'pcm'):
            self.page.tap(410,250,sounds); self.page.tap(410,350,sounds)
        self.assertEqual(json.loads(self.page.path.read_text()), self.data)
        self.assertEqual(json.loads(self.page.permissions.read_text()), {'A': False})
        self.assertEqual(self.page.path, self.root/'config/pets.json')
        self.assertEqual(sounds['A'][0].name,'unauthorized_entry.wav')
        self.page.tap(410,250,sounds); self.page.tap(410,300,sounds)
        self.assertFalse(sounds)
        self.assertTrue(ui.PetSettings(self.root).pet['allowed'])
        self.page.tap(500,440,sounds); self.assertEqual(self.page.pet['name'],'B')
        self.assertEqual(self.page.tap(560,20,sounds),'back')

    def test_failed_save_keeps_previous_permission(self):
        before = self.page.path.read_bytes()
        sounds = {}
        with patch.object(ui, 'wav_pcm',return_value=b'pcm'), patch.object(profiles.os,'replace',side_effect=OSError()):
            self.page.tap(410,250,sounds); self.page.tap(410,350,sounds)
        self.assertTrue(self.page.pet['allowed']); self.assertFalse(sounds)
        self.assertEqual(self.page.path.read_bytes(),before)

    def test_permissions_survive_new_execution_directory(self):
        with patch.object(ui, 'wav_pcm', return_value=b'pcm'):
            self.page.set_allowed(False, {})
        new_root = self.root/'next_run'
        (new_root/'config').mkdir(parents=True)
        (new_root/'config/pets.json').write_text(json.dumps(self.data))
        reopened = ui.PetSettings(new_root)
        self.assertFalse(reopened.pet['allowed'])
        self.assertTrue(reopened.pets[1]['allowed'])

    def test_avatar_and_fallback(self):
        img = MagicMock(); canvas = MagicMock()
        self.page.avatar(canvas,img,'fmt'); canvas.draw_circle.assert_called()
        d = self.root/'pet_images'; d.mkdir(); (d/'A.jpg').touch()
        self.page.avatar(canvas,img,'fmt'); canvas.draw_image.assert_called_once()
        masks = [call.args for call in canvas.draw_rect.call_args_list]
        self.assertTrue(any(x == 24 and y == 72 and w > 0 and h == 1 for x,y,w,h,*_ in masks))
        self.assertFalse(any(y == 144 and h == 1 for x,y,w,h,*_ in masks))
        img.load.side_effect = RuntimeError('bad image'); canvas.reset_mock()
        self.page.avatar(canvas,img,'fmt'); canvas.draw_circle.assert_called()
        self.page.pet.update(enter_wav='hidden.wav',exit_wav='hidden.wav')
        rendered = self.page.render(img,'fmt')
        self.assertNotIn('hidden.wav',str(rendered.draw_string.call_args_list))

    def test_permission_labels_and_description(self):
        image = MagicMock()
        self.page.menu = True
        with patch.object(ui.DeviceTheme,'button',autospec=True) as buttons:
            canvas = self.page.render(image,'fmt')
        labels = [c.args[-2:] for c in buttons.call_args_list if c.args[2]==390]
        self.assertEqual(labels,[('允许','working'),('允许','primary'),('不允许','secondary')])
        self.assertIn('描述：White coat',[c.args[2] for c in canvas.draw_string.call_args_list])


class NativeAdapterTests(unittest.TestCase):
    def test_weak_duplicate_is_not_another_pet(self):
        strong = dict(box(100), label='cat')
        weak = dict(box(101), score=.2)
        self.assertEqual(tracking.filter_pet_boxes([weak,strong]), [strong])
        # Distinct overlapping animals, two strong hypotheses and lone weak
        # observations must remain available to the safety checks / ByteTrack.
        for other in (dict(weak,x=118), dict(weak,score=.75)):
            self.assertEqual(tracking.filter_pet_boxes([other,strong]), [strong,other])
        self.assertEqual(tracking.filter_pet_boxes([weak]), [weak])

    def test_encoder_returns_no_image(self):
        frame = MagicMock()
        frame.to_jpeg.return_value = None
        with self.assertRaisesRegex(ValueError, 'no image'):
            vision.snapshot(frame)

    def test_audio_write_status_checked(self):
        maix = MagicMock()
        maix.err.Err.ERR_NONE = 0
        audio = MagicMock()
        stop = MagicMock()
        stop.is_set.return_value = False
        stop.wait.return_value = False
        with patch.dict(sys.modules, maix=maix), patch.object(audio_module, 'wav_pcm', return_value=bytes(3840)):
            audio.Player.return_value.play.return_value = 0
            self.assertTrue(audio_module.play_audio(audio, Path('test.wav'),35,stop))
            self.assertEqual(audio.Player.return_value.play.call_count,2)
            audio.Player.return_value.play.return_value = 1
            self.assertRaises(RuntimeError,audio_module.play_audio,audio,Path('test.wav'),35,stop)
            audio.Player.return_value.reset.assert_called_once()

    def test_documented_native_api_and_lost_tracks(self):
        module = MagicMock()
        obj = lambda x: type('Box',(),dict(x=x,y=100,w=80,h=80))()
        track = lambda n,x,lost=False: type('NativeTrack',(),dict(id=n,lost=lost,history=[obj(x)]))()
        engine = module.ByteTracker.return_value
        engine.update.return_value = [track(8,100),track(9,350),track(10,500,True)]
        tracker = tracking.NativeByteTracker(module)
        self.assertEqual(tracker.update([box(350),box(100)]),[(8,1),(9,0)])
        self.assertEqual(module.Object.call_args_list[0].args,(350,100,80,80,0,.92))
        engine.update.return_value = [track(8,100)]
        self.assertEqual(tracker.update([]),[])
        tracker.reset()
        self.assertEqual(module.ByteTracker.call_count,2)

    def test_ambiguous_mapping_is_not_a_live_observation(self):
        module = MagicMock()
        native = MagicMock(id=7,lost=False)
        native.history = [type('Box',(),dict(x=100,y=100,w=80,h=80))()]
        module.ByteTracker.return_value.update.return_value = [native]
        self.assertEqual(tracking.NativeByteTracker(module).update([box(100),box(100)]),[])


class GuardTests(unittest.TestCase):
    def setUp(self):
        self.native_patch = patch.object(guard, 'NativeByteTracker',PolicyTrackerDouble)
        self.native_patch.start()
        self.addCleanup(self.native_patch.stop)
        self.guard = guard.Guard({'a': ['no', 'good'], 'b': ['no2', 'good2']}, disappearance_seconds=3)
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
        self.assertFalse(guard.Guard(self.guard.sounds).awaiting_exit)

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

    def test_empty_polls_between_frames_praise_then_rearm(self):
        self.guard.disappearance_seconds = 1.5
        dog, = self.frames(box(180))
        self.confirm(dog,'a')
        self.assertEqual(self.cue(), ('a','no'))
        for i in range(50):
            self.now += 1/30
            self.visible = self.guard.update([], self.now, (100,100,500,400))
            self.guard.camera_poll(self.now+.005)
            self.guard.camera_poll(self.now+.015)
            if i < 45:
                self.assertIsNone(self.cue())
        self.assertEqual(self.cue(), ('a','good'))
        self.assertIsNone(self.cue())
        cat, = self.frames(box(350)); self.confirm(cat,'cat')
        self.assertIsNone(self.cue())
        dog, cat = self.frames(box(180),box(350)); self.confirm(dog,'a')
        self.assertEqual(self.cue(), ('a','no'))

    def test_unassigned_weak_noise_vs_real_ambiguity(self):
        dog, = self.frames(box(180)); self.confirm(dog,'a'); self.cue()
        self.guard.tracker.update = lambda boxes: []
        weak = dict(box(12),score=.15)
        self.frames(weak,count=8)
        self.assertEqual(self.guard.absence['a'][1],8)
        self.assertIsNone(self.guard.zone_clear_since)
        self.frames(box(180),count=1)
        self.assertFalse(self.guard.absence)
        self.frames(weak,count=31)
        self.assertEqual(self.cue(), ('a','good'))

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
        (prompt, names), zone, sounds, volume, margin, policy = config.identity_config()
        self.assertEqual(len(names), 3)
        self.assertIsNone(zone)
        self.assertNotIn('allowed', prompt)
        self.assertNotIn('enter_wav', prompt)
        for pair in sounds.values():
            for path in pair:
                self.assertTrue(any(audio_module.wav_pcm(path)))

    def test_allowed_identity_survives_zone_exit_not_overlap(self):
        p, = self.frames(box(21))
        visit, sent = p.visit, self.now
        self.assertTrue(self.guard.accept(p, visit, sent, self.now, 'cat-one', True))
        self.frames(box(10))
        self.assertNotEqual(visit, p.visit)
        self.assertTrue(self.guard.accept(p, visit, sent, self.now, 'cat-one', True))
        self.assertEqual(p.name, 'cat-one')
        self.assertIsNone(self.cue())
        self.frames(box(10), box(15), count=1)
        self.assertFalse(self.guard.accept(p, visit, sent, self.now, 'cat-one', True))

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
        io = hardware.HardwareIO()
        read = MagicMock(side_effect=[RuntimeError('buffer empty'), OSError(), 'frame'])
        self.assertIsNone(io.call('camera', read))
        self.assertIsNone(io.call('camera', read))
        self.assertEqual(io.call('camera', read), 'frame')
        self.assertFalse(io.failures)

    def test_scene(self):
        frame = MagicMock()
        frame.to_jpeg.return_value.to_bytes.return_value = b'full'
        self.assertEqual(vision.snapshot(frame), b'full')
        frame.crop.assert_not_called()
        raw = '{"pets":[{"name":"a","species":"dog","confidence":0.95,"center_1000":[220,290]}]}'
        results, _ = vision.parse_identity(raw, {'a':'dog'})
        self.assertEqual(vision.match_scene(results, [box(350), box(100)], 640, 480), {1:'a'})
        self.assertEqual(vision.match_scene(results*2, [box(100)], 640, 480), {0:'unknown'})
        self.assertEqual(vision.match_scene(results, [box(100),box(110)], 640, 480), {0:'unknown',1:'unknown'})
        self.assertRaises(ValueError, vision.parse_identity, raw, {'a':'cat'})

    def test_model_choice_and_confidence_filter_are_distinct(self):
        for name, score, expected, reason in [
                ('unknown', .7, 'unknown', 'model abstained'),
                ('狗狗', .6999, 'unknown', 'filtered to unknown'),
                ('狗狗', .7, '狗狗', 'passed confidence filter'),
                ('狗狗', .75, '狗狗', 'passed confidence filter'),
                ('狗狗', .8, '狗狗', 'passed confidence filter')]:
            with self.subTest(name=name, score=score):
                result, detail = vision.parse_pet(dict(name=name, species='狗', confidence=score), {'狗狗':'dog'})
                self.assertEqual(result, expected)
                self.assertIn(f'model_name={name!r}', detail)
                self.assertIn(reason, detail)

    def test_identity_diagnostics_during_track_gap_and_loss(self):
        from petguard.observations import Observation
        p, = self.frames(box(180))
        config = ('private prompt', {'a':'dog'})
        for gap, state, decision in [(0,'visible','candidate 1/2'), (1,'retained','uncertain'),
                                     (12,'lost','snapshot only')]:
            score = .8 if gap == 0 else .69
            raw = dict(name='a', species='dog', confidence=score, center_1000=[344,292])
            future = Future()
            future.set_result(vision.parse_identity(json.dumps({'pets':[raw]}), config[1]))
            obs = Observation(future, self.guard.generation, self.now, (p.box,), ((p,p.visit,0),))
            if gap:
                self.frames(count=gap)
            with self.assertLogs('pet_guard', level='INFO') as logs, patch('builtins.print') as output:
                obs.apply(self.guard, self.now, self.visible, [q.box for q in self.visible], config, 640, 480, .9)
            for text in (' '.join(logs.output), str(output.call_args_list)):
                self.assertIn("model_name='a'", text)
                self.assertIn('now='+state, text)
                self.assertIn(decision, text)
                self.assertNotIn('private prompt', text)
            self.assertIsNone(self.cue())

    def test_single_strong_track_and_timeout_case(self):
        p, = self.frames(box(180))
        profiles = {'a':'dog'}
        row = ('a','dog / a (70%)',[344,292],.70)
        strong = vision.strong_single_match([row],[p.box],profiles,640,480)
        self.assertTrue(strong)
        self.assertTrue(self.guard.accept(p,p.visit,self.now,self.now,'a',True,strong_single=strong))
        self.guard.api_outcome('Timeout', self.now+.1)
        self.assertEqual(self.cue(), ('a','no'))
        self.assertFalse(vision.strong_single_match([row],[p.box,box(350)],profiles,640,480))
        self.assertFalse(vision.strong_single_match([row],[p.box],{'a':'cat'},640,480))
        self.assertFalse(vision.strong_single_match([(*row[:3],.6999)],[p.box],profiles,640,480))
        self.assertFalse(vision.strong_single_match([row],[p.box],profiles,640,480,threshold=.95))

    def test_single_result_after_gap_remains_candidate(self):
        p, = self.frames(box(180))
        sent = self.now
        self.frames(count=1); self.frames(box(180),count=1)
        self.guard.accept(p,p.visit,sent,self.now,'a',True,strong_single=True)
        self.assertEqual((p.name,p.candidate), ('unknown','a'))
        self.assertIsNone(self.cue())

    def test_clear_zone_praises_lost_track_without_api(self):
        pet, = self.frames(box(180))
        self.confirm(pet, 'a')
        self.assertEqual(self.cue(), ('a','no'))
        self.frames(box(10), count=2)
        self.assertIsNone(self.cue())
        self.frames(box(10), count=2)
        self.assertEqual(self.cue(), ('a','good'))
        self.assertIsNone(self.cue())

    def test_clear_zone_requires_nonempty_scene_and_resets(self):
        pet, = self.frames(box(180))
        self.confirm(pet, 'a')
        self.cue()
        self.frames(box(10), count=2)
        self.frames(box(180), count=1)
        self.assertIsNone(self.cue())
        self.frames(count=4)
        self.assertIsNone(self.cue())
        self.assertIsNone(self.guard.zone_clear_since)

    def test_clear_zone_waits_if_any_box_overlaps(self):
        pet, = self.frames(box(180))
        self.confirm(pet,'a')
        self.cue()
        self.frames(box(10),box(350),count=8)
        self.assertIsNone(self.cue())
        self.assertIsNone(self.guard.zone_clear_since)

    def test_delayed_cloud_sighting_uses_capture_time(self):
        pet, = self.frames(box(180))
        self.confirm(pet,'a')
        self.cue()
        self.frames(count=10)
        since,count = self.guard.absence['a']
        self.guard.observe_scene([('a','ok',[500,500])], since-.1, self.now)
        self.assertEqual(self.guard.absence['a'], (since,count))
        captured = since+.2
        self.guard.observe_scene([('a','ok',[500,500])], captured, self.now)
        self.assertEqual(self.guard.absence['a'], (captured,0))

    def test_compact_header_and_two_buttons(self):
        image = MagicMock()
        canvas = image.Image.return_value
        with patch.object(ui.DeviceTheme,'button',autospec=True) as buttons:
            ui.overlay(image,'fmt','',False,'',False,'API冷却 3s')
        bars = [call.args for call in canvas.draw_rect.call_args_list]
        self.assertEqual(bars[0][3],40)
        self.assertEqual(len([b for b in buttons.call_args_list if b.args[3]==paths.BUTTON_TOP]),2)
        self.assertFalse(any('识别宠物' in str(c) for c in canvas.draw_string.call_args_list))

    def test_zone_draw_uses_expanded_camera_area(self):
        with tempfile.TemporaryDirectory() as folder:
            editor = zones.ZoneEditor()
            editor.begin()
            editor.touch(0,0,False)
            editor.touch(5,45,True)
            editor.touch(630,418,True)
            editor.touch(630,418,False)
            self.assertEqual(editor.rect,(5,45,630,418))

    def test_no_api_request_while_disarmed(self):
        hw = MagicMock()
        hw.display.Display.return_value.width.return_value = 640
        hw.display.Display.return_value.height.return_value = 480
        hw.app.need_exit.side_effect = [False,False,True]
        hw.touchscreen.TouchScreen.return_value.read.return_value = (0,0,False)
        detector = MagicMock(error='')
        detector.model.input_width.return_value = 640
        detector.model.input_height.return_value = 480
        detector.detect.return_value = [box(150)]
        with patch.dict(sys.modules,maix=hw), patch.object(runtime, '_busy_marker',nullcontext), \
                patch.object(runtime, 'load_key',return_value='dummy'), \
                patch.object(runtime, 'LocalDetector',return_value=detector), \
                patch.object(runtime, 'identify') as api:
            runtime.run()
            api.assert_not_called()

    def test_display_mode_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config').mkdir()
            policy = root/'config/policy.json'
            self.assertEqual(config.display_mode(root), 'dev')
            for mode, expected in [('dev','dev'), ('prod','prod'), ('invalid','dev')]:
                policy.write_text(json.dumps({'display_mode':mode}))
                self.assertEqual(config.display_mode(root), expected)
            with patch.object(Path, 'read_text', return_value='{"display_mode":"dev"}'):
                self.assertEqual(config.display_mode(Path('/maixapp/apps/pet_guard')), 'prod')

    def test_maixvision_composites_every_frame(self):
        with patch.object(runtime, 'display_mode', return_value='dev'):
            self._guard_loop(True)

    def test_guard_loop(self):
        with patch.object(runtime, 'display_mode', return_value='prod'):
            self._guard_loop(False)

    def _guard_loop(self, composite):
        hw = MagicMock()
        frame = hw.camera.Camera.return_value.read.return_value
        frame.format.return_value = hw.image.Format.FMT_RGB888
        submitted = []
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
        with patch.dict(sys.modules, maix=hw), patch.object(runtime, '_busy_marker', nullcontext), \
                patch.object(runtime, 'load_key', return_value='dummy'), patch.object(runtime, 'time') as clock, \
                patch.object(runtime, 'LocalDetector', return_value=detector), patch.object(runtime, 'snapshot') as crop, \
                patch.object(runtime, 'ThreadPoolExecutor', return_value=pool), patch.object(runtime, 'identify') as api, \
                patch.object(runtime, 'play_audio', return_value=True) as audio, \
                patch.object(runtime, 'wav_pcm', return_value=b'pcm'), \
                patch.object(runtime, 'ZoneEditor') as editor, \
                patch.object(runtime, 'identity_config', return_value=(
                    ('prompt', {'cat-1':'cat','dog-1':'dog','dog-2':'dog'}), (0.25,.35,.75,.82),
                    {'dog-1':[Path('unauthorized_entry.wav'),Path('approved_exit.wav')]},
                    35, 1, dict(warning_margin=.03,entry_frames=1,exit_frames=3,
                                retry_seconds=.5,identity_refresh_seconds=5,
                                disappearance_seconds=3,disappearance_frames=8))):
            editor.return_value.ready = True
            editor.return_value.drawing = False
            editor.return_value.bounds = [.25,.35,.75,.82]
            clock.monotonic.side_effect = [i * .4 for i in range(30)]
            clock.perf_counter.return_value = 0.0
            def capture(img):
                submitted.append('snapshot')
                return b'full'
            crop.side_effect = capture
            screen.show.side_effect = lambda img, fit: submitted.append('display')
            frame.draw_string.side_effect = lambda x,y,text,*args,**kwargs: submitted.append('controls') if text == ui.tr('settings') else None
            api.return_value = ([('cat-1','ok',[610,290]), ('dog-1','ok',[312,290])], '')
            runtime.run()
            self.assertGreaterEqual(api.call_count, 2)  # Periodic refresh remains active.
            self.assertEqual([c.args[1].name for c in audio.call_args_list], ['unauthorized_entry.wav', 'approved_exit.wav'])
            self.assertEqual(screen.show.call_count, 28)
            if composite:
                screen.add_channel.assert_not_called()
                self.assertEqual(submitted.count('controls'),28)
                for i,event in enumerate(submitted):
                    if event == 'display': self.assertEqual(submitted[i-1],'controls')
                    if event == 'snapshot': self.assertEqual(submitted[i+1],'controls')
            else:
                screen.add_channel.assert_called_once()

    def test_zone_drag_save_cancel_and_invalid(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'policy.json'
            path.write_text(json.dumps({'zone_defined':False, 'volume':35}))
            editor = zones.ZoneEditor()
            self.assertFalse(editor.ready)
            editor.begin()
            editor.touch(100,200,False)
            editor.touch(500,390,True)
            editor.touch(100,180,True)  # Reverse drag.
            editor.touch(100,180,False)
            self.assertEqual(editor.rect, (100,180,500,390))
            original = path.read_text()
            with patch.object(profiles.os, 'replace', side_effect=OSError('read only')):
                saved = editor.save()
            self.assertEqual(path.read_text(), original)
            self.assertEqual(saved, [100/640,180/480,500/640,390/480])
            self.assertTrue(editor.ready)
            self.assertFalse(editor.drawing)
            self.assertEqual(json.loads(path.read_text())['volume'], 35)
            self.assertIsNone(zones.ZoneEditor().bounds)

            editor.begin()
            editor.touch(100,200,False)
            editor.touch(100,200,True)
            editor.touch(105,205,False)
            self.assertIsNone(editor.rect)
            self.assertRaises(ValueError, editor.save)
            editor.cancel()
            self.assertEqual(editor.bounds, saved)
            self.assertTrue(editor.ready)
            self.assertFalse(zones.ZoneEditor().ready)

    def test_drawn_zone_scales_to_model_frame(self):
        zone, approach = zones.zone_geometry([.25,.5,.75,.8], 320, 240, .2, {'warning_margin':0})
        self.assertEqual(zone, (80,120,240,192))
        self.assertEqual(approach, (16,72,304,240))

    def test_optional_zone_and_legacy_saved_bounds(self):
        original = Path.read_text
        for old in ([.25,.35,.75,.82], [0,0,0,1]):
            def read(path, *args, **kwargs):
                if path.name == 'policy.json':
                    return json.dumps({'zone_defined':True, 'zone':old, 'volume':42})
                return original(path, *args, **kwargs)
            with patch.object(Path,'read_text',read):
                _, bounds, _, volume, _, _ = config.identity_config()
                self.assertIsNone(bounds)
                self.assertEqual(volume,42)
                self.assertFalse(zones.ZoneEditor().ready)
        self.assertEqual(zones.zone_geometry(None,640,480,.2,{}),(None,None))
        self.assertFalse(zones.touches_zone(box(180),None,8))

    def test_zone_inside_large_pet_box_warns(self):
        zone = (200,200,240,240)
        large = dict(x=100,y=150,w=260,h=180,label='dog',score=.95)
        self.assertTrue(zones.touches_zone(large, zone))
        self.assertTrue(zones.touches_zone(dict(x=205,y=205,w=20,h=20), zone))
        self.assertTrue(zones.touches_zone(dict(x=160,y=210,w=41,h=20), zone))
        self.assertFalse(zones.touches_zone(dict(x=160,y=210,w=40,h=20), zone))
        visible = self.guard.update([large], 1, zone)
        self.guard.update([large], 1.1, zone)
        self.guard.update([large], 1.2, zone)
        pet = visible[0]
        self.assertTrue(pet.inside)
        for _ in range(2):
            self.assertTrue(self.guard.accept(pet,pet.visit,1.2,1.2,'a',True))
        self.assertEqual(self.guard.cue([pet],1.2), ('a','no'))

    def test_rate_limit_backoff_survives_toggle(self):
        self.guard.api_outcome('HTTP 429 retry_after=90', 10)
        self.assertEqual(self.guard.scene_retry, 100)
        self.guard.reset_session()
        self.assertEqual(self.guard.scene_retry, 100)
        self.guard.api_outcome('HTTP 429', 100)
        self.assertEqual(self.guard.scene_retry, 160)
        self.guard.api_outcome('', 160)
        self.assertEqual(self.guard.scene_retry, 0)
        self.assertEqual(vision.retry_after_seconds('12'), 12)
        self.assertIsNone(vision.retry_after_seconds('invalid'))
        self.assertIsNone(vision.retry_after_seconds('nan'))

    def test_rolling_budget_survives_tracks_and_sessions(self):
        from petguard.guard import Guard
        guard = Guard({}, min_request_interval_seconds=1, max_requests_per_minute=2)
        self.assertTrue(guard.begin_request(0))
        self.assertFalse(guard.begin_request(.5))
        self.assertTrue(guard.begin_request(1))
        guard.reset_session()
        self.assertFalse(guard.begin_request(2))
        self.assertEqual(guard.request_deadline(2), 60)
        self.assertTrue(guard.begin_request(60))

    def test_mutual_best_preserves_neighboring_tracks(self):
        a,b = self.frames(box(100),box(155))
        self.assertLess(tracking.overlap(a.box,b.box), .35)
        for _ in range(10):
            visible = self.frames(box(158), box(103), count=1)
            self.assertEqual(visible,[b,a])

    def test_http429_header_no_model_body_or_secret_logging(self):
        response = MagicMock(status=429)
        response.getheader.return_value = '95'
        conn = MagicMock()
        conn.getresponse.return_value.__enter__.return_value = response
        with patch.object(vision.http.client,'HTTPSConnection',return_value=conn), \
                patch.object(vision, 'tls_context'), patch('builtins.print') as output:
            results,status = vision.identify(b'jpeg','dummy-private',('prompt',{}))
        self.assertEqual(results,[])
        self.assertEqual(status,'HTTP 429 retry_after=95.0')
        response.read.assert_not_called()
        self.assertNotIn('dummy-private',str(output.call_args_list))
        conn.close.assert_called_once()

    def test_track23_weak_overlap_does_not_erase_evidence(self):
        p, = self.frames(box(180))
        sent = self.now
        self.guard.accept(p, p.visit, sent, sent, 'a', True)
        # Strong .57 and rescue .25, IoU about .39 as in the board log.
        strong, weak = dict(box(180),score=.57), dict(box(215),score=.25)
        self.guard.tracker.update = lambda boxes: [(p.number,0)]
        self.frames(strong, weak, count=13)
        self.assertIsNone(self.cue())
        self.assertEqual(p.candidate,'a')
        self.frames(strong,count=1)
        self.assertIs(self.visible[0],p)
        self.assertTrue(self.guard.accept(p,p.visit,sent,self.now,'a',True))
        self.assertEqual(self.cue(),('a','no'))

    def test_connect_timeouts_then_chinese_identity_recovery(self):
        from petguard.observations import Observation

        name = '狗狗'
        self.guard.sounds = {name: ['no', 'good']}
        cfg = ('小型长毛犬', {name: 'dog'})
        reply = dict(name=name, species='狗', confidence=.96, center_1000=[344,292])
        conn = MagicMock()
        conn.connect.side_effect = [TimeoutError()] * 4 + [None]
        response = conn.getresponse.return_value.__enter__.return_value
        response.status = 200
        content = json.dumps({'pets': [reply]}, ensure_ascii=False)
        response.read.return_value = json.dumps({'choices': [{'message': {'content': content}}]}).encode()
        with patch.object(vision.http.client, 'HTTPSConnection', return_value=conn), \
                patch.object(vision, 'tls_context'):
            for elapsed, delay in [(4.416,2), (4.217,4), (15.605,8), (4.599,10), (1,0)]:
                pet, = self.frames(box(180))
                self.assertTrue(self.guard.begin_request(self.now))
                future = Future()
                future.set_result(vision.identify(b'jpeg', 'dummy', cfg))
                obs = Observation(future, self.guard.generation, self.now, (pet.box,), ((pet,pet.visit,0),))
                self.frames(box(180), count=round(elapsed*10))
                obs.apply(self.guard, self.now, self.visible, [pet.box], cfg, 640, 480, .9)
                if delay:
                    conn.request.assert_not_called()
                    self.assertIsNone(self.cue())
                    self.assertEqual(self.guard.scene_retry, self.now + delay)
                    self.frames(box(180), count=delay*10)
        self.assertEqual(conn.close.call_count, 5)
        conn.request.assert_called_once()
        self.assertEqual(self.guard.scene_failures, 0)
        self.assertEqual(self.cue(), (name, 'no'))

    def test_network_failure_log_is_scoped_and_redacted(self):
        import socket
        for method, failure, phase in [('connect', socket.gaierror(-2, 'private'), 'dns'),
                                       ('request', ConnectionResetError(104, 'private'), 'send'),
                                       ('getresponse', TimeoutError('private'), 'response')]:
            conn = MagicMock()
            getattr(conn, method).side_effect = failure
            with self.subTest(phase=phase), self.assertLogs('pet_guard', level='WARNING') as logs, \
                    patch.object(vision.http.client, 'HTTPSConnection', return_value=conn), \
                    patch.object(vision, 'tls_context'):
                results, status = vision.identify(b'jpeg', 'private-key', ('private prompt', {}))
            self.assertFalse(results)
            self.assertEqual(status, {'response': 'Timeout (response)', 'send': 'Network error',
                                      'dns': 'DNS error'}[phase])
            self.assertIn(f'phase={phase} type={type(failure).__name__}', logs.output[0])
            self.assertNotIn('private', str(logs.output))
            conn.close.assert_called_once()

    def test_slow_connect_discards_frame_before_send(self):
        conn = MagicMock()
        with patch.object(vision.http.client,'HTTPSConnection',return_value=conn), \
                patch.object(vision, 'tls_context'), patch.object(vision.time,'perf_counter',side_effect=[0,0,0,14,14,14]):
            self.assertEqual(vision.identify(b'jpeg','dummy',('prompt',{})),([], 'Timeout (connect)'))
        conn.request.assert_not_called()
        conn.close.assert_called_once()

    def test_session_generation_and_independent_shared_reply(self):
        a,b = self.frames(box(100),box(350))
        generation = self.guard.generation
        self.guard.reset_session()
        self.assertNotEqual(generation,self.guard.generation)
        self.assertFalse(self.guard.accept(a,0,self.now,self.now,'a',True))

    def test_drawn_small_zone_inside_pet_box(self):
        zone, _ = zones.zone_geometry([.4,.45,.5,.55],640,480,.2,{'warning_margin':.03})
        self.assertTrue(zones.touches_zone(dict(x=100,y=150,w=400,h=200),zone))

    def test_undefined_zone_blocks_guard(self):
        hw = MagicMock()
        hw.display.Display.return_value.width.return_value = 640
        hw.display.Display.return_value.height.return_value = 480
        hw.app.need_exit.side_effect = [False, True]
        hw.touchscreen.TouchScreen.return_value.read.return_value = (500,430,True)
        detector = MagicMock(error='')
        detector.model.input_width.return_value = 640
        detector.model.input_height.return_value = 480
        with patch.dict(sys.modules, maix=hw), patch.object(runtime, '_busy_marker', nullcontext), \
                patch.object(runtime, 'load_key',return_value='dummy'), \
                patch.object(runtime, 'LocalDetector',return_value=detector), \
                patch.object(runtime, 'ZoneEditor') as editor, patch.object(runtime, 'identify') as api:
            editor.return_value.ready = editor.return_value.drawing = False
            runtime.run()
            api.assert_not_called()
            hw.audio.Player.assert_not_called()

    def test_native_box_boundaries(self):
        self.assertEqual(tracking.clipped_box(dict(x=-5,y=-8,w=30,h=20),640,480),
                         dict(x=0,y=0,w=25,h=12))
        self.assertIsNone(tracking.clipped_box(dict(x=650,y=0,w=50,h=20),640,480))
        detector = tracking.LocalDetector.__new__(tracking.LocalDetector)
        detector.labels = ['dog']
        self.assertIsNone(detector._result(MagicMock(score=float('nan'),class_id=0,x=0,y=0,w=1,h=1)))
        self.assertIsNone(detector._result(MagicMock(score=.9,class_id=0,x=0,y=0,w=-1,h=1)))

    def test_faster_absence_still_requires_eight_frames(self):
        self.guard.disappearance_seconds = 1.5
        pet, = self.frames(box(180))
        self.confirm(pet, 'a')
        self.cue()
        self.frames(count=14)
        self.assertIsNone(self.cue())
        self.frames(count=3)
        self.assertEqual(self.cue(), ('a','good'))

    def test_api_cooldown_does_not_block_visible_exit(self):
        pet, = self.frames(box(21))
        self.confirm(pet, 'a')
        self.cue()
        self.guard.scene_retry = self.now + 60
        self.frames(box(10))
        self.assertFalse(self.guard.candidates(self.visible,self.now))
        self.assertEqual(self.cue(), ('a','good'))

    def test_confirmation_button_green_only_for_valid_draft(self):
        image = MagicMock()
        image.Color.from_rgb.side_effect = lambda *rgb: rgb
        for rect in (None, (100,180,300,350)):
            canvas = MagicMock()
            image.Image.return_value = canvas
            with patch.object(ui.DeviceTheme,'button',autospec=True) as painted:
                ui.overlay(image,'format','drawing',False,'',False,'识别中', (False,True,rect))
            buttons = [c for c in painted.call_args_list if c.args[3] == paths.BUTTON_TOP]
            self.assertEqual([b.args[-2] for b in buttons],
                             ['重新绘制','确认区域','取消绘制'] if rect else ['重新绘制','取消绘制'])
            if rect:
                self.assertEqual(buttons[1].args[-1],'primary')
            self.assertEqual(buttons[-1].args[-1],'secondary')

    def test_header_status_is_not_a_control(self):
        img = MagicMock()
        with patch.object(ui.DeviceTheme,'button',autospec=True) as buttons, \
                patch.object(ui.DeviceTheme,'panel',autospec=True) as panels:
            ui.overlay(img,'fmt','',False,'',False,'API 待机')
            panels.assert_not_called()  # No separate badge behind the status.
            self.assertEqual(buttons.call_args_list[0].args[-2],ui.tr('exit'))
            self.assertEqual(buttons.call_args_list[1].args[-2],'设置')
            labels = [call.args[2] for call in img.Image.return_value.draw_string.call_args_list]
            self.assertIn('API 待机', labels)
            self.assertNotIn('PG', labels)

    def test_guarding_only_shows_stop_on_right(self):
        for busy in (False, True):
            with self.subTest(busy=busy), patch.object(ui.DeviceTheme, 'button', autospec=True) as painted:
                ui.overlay(MagicMock(), 'fmt', '', busy, '', True, editor_state=(True, False, None))
                buttons = [c.args for c in painted.call_args_list if c.args[3] == paths.BUTTON_TOP]
                self.assertEqual([(b[2], b[-2]) for b in buttons], [(paths.WIDTH//2 + 4, ui.tr('stop'))])
                self.assertIsNone(ui.device_controls(True, False, False, True, busy, True)[0][2])

    def test_button_state_controls_touch_actions(self):
        controls = ui.device_controls
        self.assertEqual(controls(False,False,False,False,False,True)[1][1:],('disabled',None))
        self.assertEqual(controls(True,False,False,False,False,False)[1][1:],('disabled',None))
        self.assertEqual(controls(True,False,False,False,False,True)[1][1:],('primary','toggle'))
        self.assertEqual(controls(True,False,False,True,True,True)[1][1:],('stop','toggle'))
        self.assertEqual(controls(True,False,False,True,True,True)[0][1:],('hidden',None))
        self.assertEqual(controls(True,True,False,False,False,True)[1][2],None)

    def test_fast_overlapping_motion_stress(self):
        for i in range(3000):
            x = 40 + (i*17)%420
            boxes = [box(x),box(max(0,480-x))]
            if i%11 == 0:
                boxes = []
            visible = self.guard.update(boxes,i*.04,(100,100,500,400))
            self.assertLessEqual(len(self.guard.tracks),paths.MAX_TRACKS)
            self.assertEqual(len({id(p) for p in visible}),len(visible))
            self.assertIsNone(self.guard.cue(visible,i*.04))

    def test_noisy_frame_is_bounded(self):
        visible = self.guard.update([box(i*100) for i in range(100)],0,(0,0,500,400))
        self.assertLessEqual(len(visible),paths.MAX_DETECTIONS)
        self.assertLessEqual(len(self.guard.tracks),paths.MAX_TRACKS)
