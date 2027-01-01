"""Per-track identity, entry/exit and request scheduling policies."""
from collections import deque

from .diagnostics import LOG, timing
from .paths import APPROACH_TTL, MAX_DETECTIONS, MAX_TRACKS, MIN_SCORE, TRACK_RETENTION
from .tracking import NativeByteTracker, overlap
from .vision import retry_after_seconds
from .zones import touches_zone


class Track:
    def __init__(self, number, box, now):
        self.number = number
        self.box = box
        self.seen = now
        self.inside = False
        self.streak = 0
        self.visit = 0
        self.ambiguous_at = -1.0
        self.missed_at = -1.0
        self.warned = False
        self.name = self.candidate = 'unknown'
        self.attempts = 0
        self.retry = 0
        self.near_frames = 0
        self.first_inside = None
        self.last_evidence = None
        self.approaching = False
        self.entry_budget_reset = False
        self.clear_frames = 0
        self.first_clear = None

    def update(self, box, now, zone, approach=None, entry_frames=3, exit_frames=3):
        self.box, self.seen = box, now
        self.present = touches_zone(box, zone, 8 if self.inside else 0)
        self.clear_frames = self.clear_frames + 1 if not touches_zone(box, zone, 8) else 0
        if not self.clear_frames:
            self.first_clear = None
        elif self.first_clear is None:
            self.first_clear = now
        approaching = touches_zone(box, approach or zone)
        if approaching and not self.approaching and not self.inside and not self.entry_budget_reset:
            self.attempts = 0
        self.approaching = approaching
        self.near_frames = self.near_frames + 1 if self.approaching else 0
        if not self.inside:
            if not self.present:
                self.first_inside = None
            elif self.first_inside is None:
                self.first_inside = now
            if self.last_evidence is not None and now - self.last_evidence > APPROACH_TTL:
                self.name = self.candidate = 'unknown'
                self.last_evidence = None
        self.streak = self.streak + 1 if self.present != self.inside else 0
        if self.streak >= (exit_frames if self.inside else entry_frames):
            self.inside = self.present
            self.streak = 0
            if self.inside:
                # Preserve evidence and in-flight checks from the same approach.
                self.warned = False
                if not self.entry_budget_reset:
                    self.attempts = self.retry = 0
                    self.entry_budget_reset = True
            else:
                self.visit += 1  # Late replies cannot follow a pet out of the zone.
                # Don't start fresh cloud checks while the pet is walking away.
                self.attempts = 2
                self.retry = 0
                self.first_inside = None
                # Zone membership changed, not necessarily the animal. Guard
                # invalidates restricted identities on exit below.


class Guard:
    def __init__(self, sounds, approach=None, entry_frames=3, exit_frames=3,
                 retry_seconds=0.5, identity_refresh_seconds=5.0,
                 disappearance_seconds=1.5, disappearance_frames=8,
                 min_request_interval_seconds=3.0, max_requests_per_minute=12):
        self.sounds = sounds
        self.approach = approach
        self.tracks = []
        self.cooldown = {}
        self.next_request = 0
        self.awaiting_exit = {}
        self.entry_frames, self.exit_frames = entry_frames, exit_frames
        self.retry_seconds = retry_seconds
        self.identity_refresh_seconds = identity_refresh_seconds
        self.audio_inflight = None
        self.audio_retry = 0
        self.scene_failures = 0
        self.scene_retry = 0
        self.scene_status = ''
        self.min_request_interval_seconds = min_request_interval_seconds
        self.max_requests_per_minute = max_requests_per_minute
        self.request_times = deque()
        self.generation = 0
        self.disappearance_seconds = disappearance_seconds
        self.disappearance_frames = disappearance_frames
        self.absence = {}
        self.last_processed = None
        self.last_visible = []
        self.unresolved = True
        self.zone_clear_since = None
        self.zone_clear_frames = 0
        try:
            self.tracker = NativeByteTracker()
        except (ImportError, AttributeError) as error:
            raise RuntimeError('This firmware needs maix.tracker.ByteTracker; '
                               'verify the board MaixPy API before running guard') from error
        print('[pet_guard] Tracking: native maix.tracker.ByteTracker', flush=True)
        LOG.info('Native maix.tracker.ByteTracker initialized')

    def camera_poll(self, now):
        # A nonblocking read can be empty between two healthy camera frames.
        # It supplies no evidence either way. Break continuity only on a gap.
        if self.last_processed is not None and now-self.last_processed > .5:
            self.absence.clear()  # No elapsed-camera-stall credit.
            self.zone_clear_since = None
            self.zone_clear_frames = 0

    def update(self, boxes, now, zone):
        self.camera_poll(now)
        self.last_processed = now
        # This is a scene-level exit observation, not an identity transfer.
        # Require a nonempty scene; empty scenes retain the longer absence rule.
        if any(b['score'] >= MIN_SCORE for b in boxes) and not any(touches_zone(box, zone, 8) for box in boxes):
            if self.zone_clear_since is None:
                self.zone_clear_since = now
            self.zone_clear_frames += 1
        else:
            self.zone_clear_since = None
            self.zone_clear_frames = 0
        # Match by geometry, not YOLO species: cat/dog labels can flicker.
        boxes = boxes[:MAX_DETECTIONS]
        old = sorted((p for p in self.tracks if now-p.seen < TRACK_RETENTION),
                     key=lambda p: p.seen, reverse=True)[:MAX_TRACKS]
        by_id = {p.number: p for p in old}
        assignments = self.tracker.update(boxes)
        # A weak observation of another previously established track can still
        # indicate a crossing. An uncorroborated rescue box cannot prove one.
        credible = {i for n, i in assignments if n in by_id}
        visible = []
        for number, i in assignments:
            box = boxes[i]
            pet = by_id.get(number)
            if pet is None:
                pet = Track(number, box, now)
                LOG.info('New track=%d existing=%d', pet.number, len(old))
            # Only two credible detections can invalidate personalized evidence.
            # Keep every raw box for conservative absence and scene matching.
            if box['score'] < MIN_SCORE and i not in credible:
                continue
            competitor = next((other for k, other in enumerate(boxes) if i != k
                               and (other['score'] >= MIN_SCORE or k in credible)
                               and overlap(box, other) > 0.35), None)
            if competitor is not None:
                # Keep native continuity, but invalidate personalized evidence.
                if pet in old and pet.ambiguous_at < pet.seen:
                    LOG.info('Overlap track=%d boxes=%s/%.2f and %s/%.2f IoU=%.2f', number,
                             box['label'], box['score'], competitor['label'], competitor['score'], overlap(box, competitor))
                pet.name = pet.candidate = 'unknown'
                pet.last_evidence = None
                pet.visit += 1
                pet.ambiguous_at = now
                continue
            if any(k != i and overlap(box, other) > .35 for k, other in enumerate(boxes)):
                # Weak-only competition: await a clean frame before acting,
                # without losing the identity of a strongly observed native ID.
                if pet in old and box['score'] >= MIN_SCORE:
                    pet.seen = now
                continue
            if box['score'] < MIN_SCORE:
                # ByteTrack may rescue the ID with this detection, but it is
                # insufficient evidence for zone decisions or cloud association.
                continue
            previous_visit = pet.visit
            pet.update(box, now, zone, self.approach, self.entry_frames, self.exit_frames)
            if pet.visit != previous_visit and (pet.candidate in self.sounds or pet.name in self.sounds):
                pet.candidate = 'unknown'
                pet.last_evidence = None
                if not pet.warned:
                    pet.name = 'unknown'
            visible.append(pet)
        missing = [p for p in old if p not in visible]
        for p in missing:
            p.missed_at = now
            p.streak = 0
            p.clear_frames = 0
            p.first_clear = None
            p.near_frames = 0
            if not p.inside:
                p.first_inside = None
        self.tracks = (visible + missing)[:MAX_TRACKS]
        self.last_visible = visible
        # Weak, unassigned proposals are not observations. A strong box hidden
        # by ambiguity or a weak rescue of an established ID still blocks absence.
        observed = {id(p.box) for p in visible}
        self.unresolved = (any(id(b) not in observed and (b['score'] >= MIN_SCORE or i in credible)
                               for i,b in enumerate(boxes)) or any(p.name == 'unknown' for p in visible))
        for name in self.awaiting_exit:
            if self.unresolved or any(p.name == name for p in visible):
                self.absence.pop(name, None)
            else:
                since, count = self.absence.get(name, (now, 0))
                self.absence[name] = since, count+1
        return visible

    def rejection(self, pet, visit, sent, now, name, automatic):
        if pet not in self.tracks:
            return 'track lost or ambiguous'
        if now-sent > 12:
            return 'snapshot expired'
        if pet.ambiguous_at >= sent:
            return 'overlap since capture'
        # Names here have already passed the configured-name/species validator.
        allowed_identity = name != 'unknown' and name not in self.sounds
        if automatic and pet.visit != visit and not allowed_identity:
            return 'zone visit changed'
        if automatic and not allowed_identity and not self.eligible_position(pet):
            return 'outside approach'
        if name != 'unknown' and any(other is not pet and other.name == name for other in self.tracks):
            return 'name already tracked'
        return ''

    def accept(self, pet, visit, sent, now, name, automatic, strong_single=False):
        if self.rejection(pet, visit, sent, now, name, automatic):
            return False
        conflict = any(old not in ('unknown', name) for old in (pet.name, pet.candidate))
        if automatic and pet.name != 'unknown' and name != pet.name:
            # Never act on a previous identity after contradictory evidence.
            pet.name = 'unknown'
            pet.warned = False
        if (not automatic or name == pet.candidate or
                (strong_single and not conflict and pet.missed_at < sent and pet in self.last_visible)):
            pet.name = name
        pet.candidate = name
        pet.last_evidence = sent
        return True

    def eligible_position(self, pet):
        if self.awaiting_exit and not pet.inside:
            return True  # Re-identify a visible replacement track for pending praise.
        if pet.inside:
            return pet.present
        return self.approach is not None and pet.approaching and not pet.warned

    def candidates(self, visible, now):
        if now < self.request_deadline(now):
            return []
        return self.due_tracks(visible, now)

    def due_tracks(self, visible, now):
        candidates = [p for p in visible if self.eligible_position(p) and
                (p.inside or p.near_frames >= 2 or (self.awaiting_exit and p.clear_frames >= self.exit_frames))
                and (p.name == 'unknown' or p.last_evidence is None
                     or now-p.last_evidence >= self.identity_refresh_seconds) and now >= p.retry]
        return sorted(candidates, key=lambda p: (not p.inside, p.name != 'unknown', p.number))

    def request_deadline(self, now):
        while self.request_times and now-self.request_times[0] >= 60:
            self.request_times.popleft()
        budget = self.request_times[0]+60 if len(self.request_times) >= self.max_requests_per_minute else 0
        return max(self.next_request, self.scene_retry, budget)

    def begin_request(self, now):
        if now < self.request_deadline(now):
            return False
        self.request_times.append(now)
        self.next_request = now + max(self.retry_seconds, self.min_request_interval_seconds)
        return True

    def api_outcome(self, status, now):
        self.scene_status = status
        if status and status != 'No pets':
            self.scene_failures += 1
            before_upload = status in ('DNS error', 'Connection error', 'Timeout (connect)')
            delay = min(10 if before_upload else 60, 2 ** min(self.scene_failures, 6))
            if status.startswith('HTTP 429'):
                delay = min(300, 30 * 2 ** min(self.scene_failures-1, 4))
                if 'retry_after=' in status:
                    supplied = retry_after_seconds(status.split('retry_after=')[-1])
                    if supplied is not None:
                        delay = max(delay, supplied)
            self.scene_retry = now + delay
            LOG.info('MAP cooldown status=%s delay=%.1fs', status, delay)
            print(f'[pet_guard] {status}; API cooldown {delay:.1f}s', flush=True)
        else:
            self.scene_failures = 0
            self.scene_retry = 0

    def observe_scene(self, results, captured, now):
        if now-captured > 12:
            return
        for name, *_ in results:
            names = list(self.awaiting_exit) if name == 'unknown' else [name]
            for known in names:
                # An old photo cannot erase absence already measured since it.
                if known in self.absence:
                    since, count = self.absence[known]
                    if captured > since:
                        self.absence[known] = captured, 0

    def cue(self, visible, now):
        if self.audio_inflight or now < self.audio_retry:
            return None
        for p in visible:
            if p.name not in self.sounds or p.inside != p.present:
                continue
            if p.inside and p.name not in self.awaiting_exit and not p.warned and now >= self.cooldown.get(p.name, 0):
                timing(f'track={p.number} first_inside_to_warning={now-p.first_inside:.3f}s')
                p.warned = True
                self.audio_inflight = (p, p.name, 'enter')
                return p.name, self.sounds[p.name][0]
            if (not p.inside and p.clear_frames >= self.exit_frames and p.name in self.awaiting_exit
                    and not any(other is not p and other.name == p.name for other in self.tracks)):
                name = p.name
                self.audio_inflight = (p, name, 'exit')
                if p.first_clear is not None:
                    timing(f'track={p.number} first_clear_to_praise={now-p.first_clear:.3f}s')
                print(f'[pet_guard] Exit confirmed: #{p.number} {name}', flush=True)
                return name, self.sounds[name][1]
        if (self.zone_clear_since is not None and now-self.zone_clear_since >= .25
                and self.zone_clear_frames >= self.exit_frames):
            for name, pet in self.awaiting_exit.items():
                self.audio_inflight = (pet, name, 'exit')
                print(f'[pet_guard] Exit by clear zone: {name} '
                      f'{now-self.zone_clear_since:.2f}s/{self.zone_clear_frames} frames', flush=True)
                return name, self.sounds[name][1]
        for name, (since, count) in self.absence.items():
            if (name in self.awaiting_exit and now-since >= self.disappearance_seconds
                    and count >= self.disappearance_frames and not self.unresolved
                    and not any(p.name == name for p in visible)):
                self.audio_inflight = (self.awaiting_exit[name], name, 'exit')
                print(f'[pet_guard] Exit by absence: {name} {now-since:.1f}s/{count} frames', flush=True)
                return name, self.sounds[name][1]

    def audio_finished(self, success, now):
        if self.audio_inflight is None:
            return
        pet, name, kind = self.audio_inflight
        self.audio_inflight = None
        if not success:
            LOG.warning('Audio incomplete pet=%s cue=%s; remains retryable', name, kind)
            if kind == 'enter':
                pet.warned = False
            self.audio_retry = now + 2
            return
        if kind == 'enter':
            self.awaiting_exit[name] = pet
            self.absence.pop(name, None)
        else:
            self.awaiting_exit.pop(name, None)
            self.absence.pop(name, None)
            self.cooldown.pop(name, None)
            pet.warned = False
            # Keep confirmed identity for an immediate genuine re-entry.
        LOG.info('Audio completed pet=%s cue=%s pending_praise=%s', name, kind, sorted(self.awaiting_exit))
        print(f'[pet_guard] Cue {kind} completed: {name}; pending praise={list(self.awaiting_exit)}', flush=True)

    def reset_session(self):
        self.generation += 1
        self.tracker.reset()
        self.tracks.clear()
        self.awaiting_exit.clear()
        self.absence.clear()
        self.audio_inflight = None
        self.audio_retry = 0
        self.cooldown.clear()
        self.last_processed = None
        self.last_visible = []
        self.unresolved = True
        self.zone_clear_since = None
        self.zone_clear_frames = 0
        # Session controls must not bypass server rate limits.
