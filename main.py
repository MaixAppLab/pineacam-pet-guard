"""Pet Guard: multi-pet tracking and opt-in zone monitoring.

The YOLO model is optional during startup. If it is not installed at the
configured path, the camera/speaker smoke test continues and the overlay shows
that local detection is unavailable.
"""

import base64
import faulthandler
import http.client
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import ssl
import threading
import math
import struct
import time
import wave
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load_key():
    """Load local key/value settings without logging or transmitting secrets.

    This intentionally avoids a third-party dotenv dependency. Existing
    environment variables win, and only simple KEY=value lines are accepted.
    The API key is used later only as an HTTP Authorization header; it is never
    included in a model prompt or printed.
    """
    key = os.getenv("PET_GUARD_API_KEY", "").strip()
    if key:
        return key
    candidates = (
        Path(os.getenv("PET_GUARD_ENV_FILE", "")) if os.getenv("PET_GUARD_ENV_FILE") else None,
        DATA / ".env",
        Path(__file__).with_name(".env"),
    )
    for path in candidates:
        if path is None or not path.is_file():
            continue
        try:
            for raw in path.read_text(encoding="utf-8").splitlines():
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, value = line.split("=", 1)
                name, value = name.strip(), value.strip()
                if name == "PET_GUARD_API_KEY" and value.strip("\"'"):
                    return value.strip("\"'")
        except (OSError, UnicodeError):
            # A missing/unreadable optional env file must not stop the camera
            # smoke test. The API layer will report a missing key later.
            continue
    return ""


WIDTH = 640
HEIGHT = 480
BUSY = Path("/maixapp/modelbest/run/busy")
BUSY_OWNER = Path("/tmp/pet_guard.busy.owner")
SOUND = Path(__file__).with_name("speaker_test.wav")
MODEL = Path(os.getenv("PET_GUARD_MODEL", "/root/models/yolo11n.mud"))
MIN_SCORE = 0.45
TARGETS = {"cat", "dog"}
DATA = Path("/root/.local/share/pet_guard")
VLM = "MiniCPM-V-4.7-35B-A3B"
APPROACH_TTL = 12
TRACK_RETENTION = 1.0


def timing(message):
    LOG.info('Timing %s', message)
    print('[pet_guard] Timing', message, flush=True)
LOG = logging.getLogger('pet_guard')
LOG.addHandler(logging.NullHandler())
LOG.propagate = False


def start():
    """Keep diagnostics on the board even if the IDE console disappears."""
    with ExitStack() as cleanup:
        try:
            DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
            handler = RotatingFileHandler(DATA / 'guard.log', maxBytes=128*1024, backupCount=1)
            handler.setFormatter(logging.Formatter('%(asctime)s pid=%(process)d %(message)s'))
            LOG.setLevel(logging.INFO)
            LOG.addHandler(handler)
            cleanup.callback(handler.close)
            cleanup.callback(LOG.removeHandler, handler)
            if not faulthandler.is_enabled():
                faults = DATA / 'fault.log'
                if faults.exists() and faults.stat().st_size > 128*1024:
                    faults.replace(DATA / 'fault.log.1')
                stream = cleanup.enter_context(faults.open('a'))
                faulthandler.enable(stream)
                cleanup.callback(faulthandler.disable)
        except (OSError, RuntimeError):
            print('[pet_guard] Board diagnostics partially unavailable', flush=True)
        LOG.info('Starting')
        try:
            run()
        except BaseException as error:
            # Do not log exception text, request data or local variables.
            tb = error.__traceback__
            while tb and tb.tb_next:
                tb = tb.tb_next
            LOG.error('Exit %s at %s:%s', type(error).__name__, tb.tb_frame.f_code.co_name, tb.tb_lineno)
            raise
        LOG.info('Normal exit; resources released')


def identity_config():
    # Prefer the persistent pair for MaixVision's temporary single-file runs.
    root = DATA if (DATA / "pets.json").is_file() else Path(__file__).parent
    settings = json.loads((root / "pets.json").read_text(encoding="utf-8"))
    pets = settings['pets']
    settings = json.loads((root / 'policy.json').read_text(encoding='utf-8'))
    zone = settings['zone']
    if len(zone) != 4 or not (0 <= zone[0] < zone[2] <= 1 and 0 <= zone[1] < zone[3] <= 1):
        raise ValueError('Invalid normalized zone')
    volume = settings.get('volume', 35)
    if type(volume) is not int or not 0 <= volume <= 100:
        raise ValueError('Invalid volume')
    sounds = {}
    template = (root / "prompts/pet_identity.txt").read_text(encoding="utf-8")
    names = {}
    for pet in pets:
        name, species = pet["name"], pet["species"]
        if not name or name in names or name == "unknown" or species not in TARGETS:
            raise ValueError("Invalid pet")
        names[name] = species
        if type(pet['allowed']) is not bool:
            raise ValueError('allowed must be boolean')
        if not pet['allowed']:
            paths = []
            for field in ('enter_wav', 'exit_wav'):
                filename = pet[field]
                if Path(filename).name != filename or not filename.endswith('.wav'):
                    raise ValueError('Expected a WAV filename')
                paths.append(root / 'sounds' / filename)
            sounds[name] = paths
    if not names or template.count("{{PETS_JSON}}") != 1 or 'center_1000' not in template:
        raise ValueError("Invalid configuration")
    profiles = [{k: pet[k] for k in ('name', 'species', 'colors', 'size', 'description')} for pet in pets]
    prompt = template.replace("{{PETS_JSON}}", json.dumps(profiles, ensure_ascii=False))
    margin = settings.get('approach_margin', 0.20)
    if type(margin) not in (int, float) or not 0 <= margin <= 1:
        raise ValueError('Invalid approach_margin')
    policy = settings
    defaults = dict(warning_margin=0.03, entry_frames=1, exit_frames=3,
                    retry_seconds=0.5, identity_refresh_seconds=5.0,
                    disappearance_seconds=3.0, disappearance_frames=8)
    for field, default in defaults.items():
        value = policy.get(field, default)
        limit = {'warning_margin': (0,.2), 'retry_seconds': (.25,60),
                 'identity_refresh_seconds': (1,60), 'disappearance_seconds': (1,30),
                 'disappearance_frames': (2,120)}.get(field, (1,10))
        if type(value) not in (int, float) or not limit[0] <= value <= limit[1]:
            raise ValueError('Invalid policy setting')
        if field.endswith('_frames') and type(value) is not int:
            raise ValueError('Expected integer frames')
        defaults[field] = value
    return (prompt, names), zone, sounds, volume, margin, defaults


def snapshot(frame):
    # Encode once, before drawing the zone, names or YOLO boxes.
    jpeg = bytes(frame.to_jpeg(quality=90).to_bytes())
    if not jpeg or len(jpeg) > 512 * 1024:
        raise ValueError('Invalid JPEG size')
    return jpeg


def parse_identity(text, names):
    data = json.loads(text.strip().removeprefix('```json').removesuffix('```'))
    pets = data['pets']
    if not isinstance(pets, list) or len(pets) > 12:
        raise ValueError('Invalid pet list')
    results = []
    seen = set()
    for pet in pets:
        name, status = parse_pet(pet, names)
        if name != 'unknown' and name in seen:
            raise ValueError('Duplicate name')
        seen.add(name)
        center = pet.get('center_1000')
        if not (isinstance(center, list) and len(center) == 2 and
                all(type(n) in (int, float) and 0 <= n <= 1000 for n in center)):
            center = None
        results.append((name, status, center))
    return results, 'No pets' if not results else ''


def parse_pet(data, names):
    species, name, score = data['species'], data['name'], data['confidence']
    if species not in ("cat", "dog", "unknown") or (name != "unknown" and names.get(name) != species):
        raise ValueError("Invalid identity")
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("Invalid score")
    if score < 0.8:
        name = "unknown"
    return name, f"{species} / {name} ({score:.0%})"


def identify(jpeg, key, config):
    """One HTTPS request, no redirects, retries, raw replies or exception logs."""
    start_time = time.perf_counter()
    prompt, names = config
    content = [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()}},
        {"type": "text", "text": prompt},
    ]
    body = json.dumps({"model": VLM, "temperature": 0, "max_tokens": 512,
                       "messages": [{"role": "user", "content": content}]})
    try:
        conn = http.client.HTTPSConnection("api.modelbest.cn", timeout=15, context=ssl.create_default_context())
        try:
            prepared = time.perf_counter()
            conn.connect()
            connected = time.perf_counter()
            conn.request("POST", "/v1/chat/completions", body, {
                "Authorization": "Bearer " + key, "Content-Type": "application/json"})
            uploaded = time.perf_counter()
            with conn.getresponse() as response:
                if response.status != 200:
                    status = f"HTTP {response.status}"
                else:
                    reply = json.loads(response.read(65536))
                    result = parse_identity(reply['choices'][0]['message']['content'], names)
                    end = time.perf_counter()
                    timing(f'prepare={prepared-start_time:.3f}s connect={connected-prepared:.3f}s '
                           f'send={uploaded-connected:.3f}s wait_read_parse={end-uploaded:.3f}s '
                           f'worker={end-start_time:.3f}s')
                    return result
        finally:
            conn.close()
    except TimeoutError:
        status = "Timeout"
    except ssl.SSLError:
        status = "TLS error"
    except (OSError, http.client.HTTPException):
        status = "Network error"
    except Exception:
        status = "Invalid response"
    return [], status


@contextmanager
def _busy_marker():
    """Reserve the shared camera/audio resources for this process."""
    owner = str(os.getpid())
    try:
        with BUSY.open("x") as marker:
            marker.write(owner)
    except FileExistsError:
        raise RuntimeError(
            f"松果CAM硬件正在被占用: {BUSY}; "
            "请先退出首页应用、O5 Harness或另一个调试进程"
        )

    try:
        BUSY_OWNER.write_text(owner, encoding="ascii")
        yield
    finally:
        try:
            if BUSY.is_file() and BUSY.read_text(encoding="ascii") == owner:
                BUSY.unlink()
        finally:
            BUSY_OWNER.unlink(missing_ok=True)


def test_pcm(path):
    """Load the bundled test sound, or generate a self-contained fallback beep.

    MaixVision's temporary single-file run can omit neighboring binary assets.
    The installed app still uses speaker_test.wav, while the fallback keeps
    the camera/speaker smoke test runnable from that temporary directory.
    """
    if not path.is_file():
        print(
            f"[pet_guard] {path.name} was not copied by MaixVision; "
            "using generated speaker test tone",
            flush=True,
        )
        sample_rate = 24000
        duration = 0.35
        frequency = 880
        amplitude = 10000
        count = int(sample_rate * duration)
        pcm = bytearray()
        for index in range(count):
            envelope = min(1.0, index / 480, (count - index) / 480)
            value = int(amplitude * envelope * math.sin(2 * math.pi * frequency * index / sample_rate))
            pcm.extend(struct.pack("<h", value))
        return bytes(pcm)

    return wav_pcm(path)


def wav_pcm(path):
    with wave.open(str(path), "rb") as source:
        if source.getnchannels() != 1 or source.getsampwidth() != 2:
            raise ValueError(f"{path.name} must be mono 16-bit PCM")
        if source.getframerate() != 24000:
            raise ValueError(f"{path.name} must be sampled at 24000 Hz")
        if not 0 < source.getnframes() <= 240000:
            raise ValueError('Expected a nonempty WAV up to 10 seconds')
        return source.readframes(source.getnframes())


def play_audio(audio, path, volume, stop, queued=None):
    pcm = test_pcm(path) if path == SOUND else wav_pcm(path)
    player = audio.Player(sample_rate=24000, channel=1, block=True)
    player.volume(volume)
    for offset in range(0, len(pcm), 1920):
        if stop.is_set():
            player.reset()
            return False
        player.play(pcm[offset:offset + 1920])
        if offset == 0 and queued is not None:
            timing(f'queue_to_first_audio_write={time.perf_counter()-queued:.3f}s')
    # Keep the player alive while the final buffered audio drains.
    return not stop.wait(0.25)


def overlay(image, fmt, message, playing, detector_status, armed, identify_label='识别宠物'):
    """Create the transparent status layer shown above the camera preview."""
    canvas = image.Image(
        WIDTH,
        HEIGHT,
        fmt,
        bg=image.Color.from_rgba(0, 0, 0, 0),
    )
    dark = image.Color.from_rgba(9, 37, 34, 0.88)
    green = image.Color.from_rgb(15, 126, 103)
    mint = image.Color.from_rgb(166, 247, 215)

    canvas.draw_rect(0, 0, WIDTH, 64, dark, -1)
    canvas.draw_string(18, 18, "宠物守门员 · YOLO + MiniCPM-V", mint, font="pet", wrap=False)
    for i, label in enumerate(('播放中' if playing else '测试声音', identify_label, '停止看守' if armed else '开始看守')):
        fill = green if i == 2 else dark
        if i == 1 and identify_label not in ('识别宠物', '自动模式'):
            fill = image.Color.from_rgb(172, 87, 8)
        canvas.draw_rect(4 + i * 213, HEIGHT - 70, 205, 58, fill, -1)
        canvas.draw_string(60 + i * 213, HEIGHT - 51, label, mint, font='pet', wrap=False)
    canvas.draw_rect(0, 64, WIDTH, 80, dark, -1)
    canvas.draw_string(18, 76, message, image.COLOR_WHITE, font="pet", wrap=False)
    canvas.draw_string(18, 108, detector_status, image.COLOR_WHITE, font="pet", wrap=False)
    return canvas


def open_touch(touchscreen):
    """Allow the touchscreen device a short time to appear after app startup."""
    for attempt in range(4):
        try:
            return touchscreen.TouchScreen()
        except RuntimeError as error:
            if "Can't find touch screen device" not in str(error) or attempt == 3:
                raise
            time.sleep(0.25)


class LocalDetector:
    """Adapter around the documented MaixPy YOLO11 API.

    The model is deliberately optional so Milestone 1 remains usable before a
    YOLO .mud file is copied to the board. Result extraction is kept in one
    place here rather than spread through the display loop.
    """

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model = None
        self.labels = []
        self.error = ""
        if not self.model_path.is_file():
            self.error = f"模型不存在: {self.model_path}"
            return
        try:
            from maix import nn

            # The box must belong to the exact frame cropped on a tap.
            self.model = nn.YOLO11(model=str(self.model_path), dual_buff=False)
            self.labels = list(self.model.labels)
            print(
                f"[pet_guard] YOLO loaded: {self.model_path}, labels={self.labels}",
                flush=True,
            )
        except Exception as error:
            self.model = None
            self.error = f"YOLO加载失败: {type(error).__name__}"
            print(f"[pet_guard] {self.error}: {error}", flush=True)

    def _result(self, item):
        try:
            score = float(item.score)
            class_id = int(item.class_id)
            x, y, w, h = int(item.x), int(item.y), int(item.w), int(item.h)
        except (TypeError, ValueError):
            return None
        label = self.labels[class_id] if 0 <= class_id < len(self.labels) else str(class_id)
        return dict(label=label.lower(), score=score, x=x, y=y, w=w, h=h)

    def detect(self, frame):
        if self.model is None:
            return []
        found = self.model.detect(frame, conf_th=MIN_SCORE, iou_th=0.45)
        results = []
        for item in found or []:
            result = self._result(item)
            if result and result["score"] >= MIN_SCORE and result["label"] in TARGETS:
                results.append(result)
        return results


def overlap(a, b):
    def span(axis, size):
        return max(0, min(a[axis]+a[size], b[axis]+b[size]) - max(a[axis], b[axis]))
    area = span('x', 'w') * span('y', 'h')
    return area / max(1, a['w']*a['h'] + b['w']*b['h'] - area)


def touches_zone(box, zone, margin=0):
    l, t, r, b = zone
    return (box['w'] > 0 and box['h'] > 0 and box['x'] < r + margin
            and box['x'] + box['w'] > l - margin and box['y'] < b + margin
            and box['y'] + box['h'] > t - margin)


class Track:
    def __init__(self, number, box, now):
        self.number = number
        self.box = box
        self.seen = now
        self.inside = False
        self.streak = 0
        self.visit = 0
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

    def update(self, box, now, zone, approach=None, entry_frames=3, exit_frames=3):
        self.box, self.seen = box, now
        self.present = touches_zone(box, zone, 8 if self.inside else 0)
        self.clear_frames = self.clear_frames + 1 if not touches_zone(box, zone, 8) else 0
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
                self.candidate = 'unknown'
                self.last_evidence = None
                self.first_inside = None
                if not self.warned:
                    self.name = 'unknown'


class Guard:
    def __init__(self, sounds, approach=None, entry_frames=3, exit_frames=3,
                 retry_seconds=0.5, identity_refresh_seconds=5.0,
                 disappearance_seconds=3.0, disappearance_frames=8):
        self.sounds = sounds
        self.approach = approach
        self.tracks = []
        self.serial = 0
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
        self.disappearance_seconds = disappearance_seconds
        self.disappearance_frames = disappearance_frames
        self.absence = {}
        self.last_processed = None
        self.last_visible = []
        self.unresolved = True

    def update(self, boxes, now, zone):
        if self.last_processed is not None and now-self.last_processed > .5:
            self.absence.clear()  # No elapsed-camera-stall credit.
        self.last_processed = now
        # Match by geometry, not YOLO species: cat/dog labels can flicker.
        old = [p for p in self.tracks if now - p.seen < TRACK_RETENTION]
        matches = [[p for p in old if overlap(p.box, box) >= 0.25] for box in boxes]
        visible = []
        ambiguous = set()
        for i, (box, candidates) in enumerate(zip(boxes, matches)):
            if (any(i != j and overlap(box, other) > 0.35 for j, other in enumerate(boxes))
                    or len(candidates) > 1 or any(sum(p in group for group in matches) > 1 for p in candidates)):
                ambiguous.update(candidates)
                continue  # Don't transfer identities through a crossing.
            if candidates:
                pet = candidates[0]
            else:
                self.serial += 1
                pet = Track(self.serial, box, now)
            pet.update(box, now, zone, self.approach, self.entry_frames, self.exit_frames)
            visible.append(pet)
        missing = [p for p in old if p not in visible and p not in ambiguous]
        for p in missing:
            p.streak = 0
            p.clear_frames = 0
            p.near_frames = 0
            if not p.inside:
                p.first_inside = None
        self.tracks = visible + missing
        self.last_visible = visible
        self.unresolved = len(boxes) != len(visible) or any(p.name == 'unknown' for p in visible)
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
        if automatic and pet.visit != visit:
            return 'visit changed'
        if automatic and not self.eligible_position(pet):
            return 'outside approach'
        if name != 'unknown' and any(other is not pet and other.name == name for other in self.tracks):
            return 'name already tracked'
        return ''

    def accept(self, pet, visit, sent, now, name, automatic):
        if self.rejection(pet, visit, sent, now, name, automatic):
            return False
        if automatic and pet.name != 'unknown' and name != pet.name:
            # Never act on a previous identity after contradictory evidence.
            pet.name = 'unknown'
            pet.warned = False
        if not automatic or name == pet.candidate:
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
        if now < max(self.next_request, self.scene_retry):
            return []
        return [p for p in visible if self.eligible_position(p) and
                (p.inside or p.near_frames >= 2 or (self.awaiting_exit and p.clear_frames >= self.exit_frames))
                and (p.name == 'unknown' or p.last_evidence is None
                     or now-p.last_evidence >= self.identity_refresh_seconds) and now >= p.retry]

    def api_outcome(self, status, now):
        if status and status != 'No pets':
            self.scene_failures += 1
            self.scene_retry = now + min(60, 2 ** min(self.scene_failures, 6))
        else:
            self.scene_failures = 0
            self.scene_retry = 0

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
                print(f'[pet_guard] Exit confirmed: #{p.number} {name}', flush=True)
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

    def reset_session(self):
        self.tracks.clear()
        self.awaiting_exit.clear()
        self.absence.clear()
        self.audio_inflight = None
        self.audio_retry = 0
        self.cooldown.clear()
        self.last_processed = None
        self.last_visible = []
        self.unresolved = True
        self.next_request = self.scene_retry = 0
        self.scene_failures = 0


def match_scene(results, boxes, width, height):
    # Compare with ALL original boxes, even those outside the zone. Never
    # assign by response order, or guess when two pets share one box.
    matches = {}
    for name, _, center in results:
        if center is None:
            continue
        x, y = center[0] * width / 1000, center[1] * height / 1000
        hits = [i for i, b in enumerate(boxes) if b['x'] <= x < b['x'] + b['w']
                and b['y'] <= y < b['y'] + b['h']]
        for i in hits:
            matches[i] = name if len(hits) == 1 and i not in matches else 'unknown'
    return matches


def draw_detections(frame, tracks, image, zone):
    """Draw local YOLO results directly on the camera frame."""
    l, t, r, b = zone
    frame.draw_rect(l, t, r-l, b-t, image.Color.from_rgb(255, 208, 30), 2)
    for pet in tracks:
        item = pet.box
        x, y, w, h = item["x"], item["y"], item["w"], item["h"]
        color = image.Color.from_rgb(60, 220, 120) if item["label"] == "cat" else image.Color.from_rgb(255, 90, 70)
        frame.draw_rect(x, y, w, h, color, 3)
        frame.draw_rect(x+w//2-3, y+h-5, 6, 5, color, -1)
        text = f'#{pet.number} {pet.name} {item["label"]} {item["score"]:.2f}'
        frame.draw_string(x, max(4, y - 24), text, color, font="pet", wrap=False)


class HardwareIO:
    """Tolerate transient driver failures without reopening live hardware."""
    def __init__(self):
        self.failures = {}

    def call(self, stage, fn, *args, **kwargs):
        try:
            value = fn(*args, **kwargs)
        except (RuntimeError, OSError) as error:
            if stage == 'camera' and 'buffer empty' in str(error).lower():
                return None
            count = self.failures.get(stage, 0) + 1
            self.failures[stage] = count
            if count in (1, 10):
                LOG.warning('%s %s consecutive=%d', stage, type(error).__name__, count)
            if count >= 10:
                raise
            time.sleep(0.03)
            return None
        self.failures.pop(stage, None)
        return value


def run():
    from maix import app, audio, camera, display, image, touchscreen

    with _busy_marker(), ExitStack() as resources:
        started = time.monotonic()
        image.load_font("pet", "/maixapp/share/font/sans.ttf", 22)

        screen = display.Display()
        resources.callback(screen.close)
        if (screen.width(), screen.height()) != (WIDTH, HEIGHT):
            raise RuntimeError(f"expected {WIDTH}x{HEIGHT} display")

        detector = LocalDetector(MODEL)

        # YOLO models require their declared input format. The yolo11n model
        # expects RGB888, while the preview-only fallback uses NV21/YVU420SP.
        # Let the loaded detector define the camera format to avoid an implicit
        # conversion that this MaixPy runtime does not perform for detect().
        if detector.model is not None:
            camera_width = detector.model.input_width()
            camera_height = detector.model.input_height()
            camera_format = detector.model.input_format()
        else:
            camera_width = WIDTH
            camera_height = HEIGHT
            camera_format = image.Format.FMT_YVU420SP
        cam = camera.Camera(
            camera_width,
            camera_height,
            camera_format,
            fps=30,
            buff_num=5,
        )
        resources.callback(cam.close)

        touch = open_touch(touchscreen)
        resources.callback(touch.close)

        layer = screen.add_channel()
        resources.callback(layer.close)

        pressed = False
        key = load_key()
        config = None
        try:
            config, bounds, sounds, volume, margin, policy = identity_config()
            message = "VLM: ready" if key else "VLM: missing key"
        except Exception:
            message = "Check pets.json, policy.json and prompt"
            bounds, sounds, volume, margin = (0, 0, 1, 1), {}, 35, 0
            policy = dict(warning_margin=0, entry_frames=3, exit_frames=3,
                          retry_seconds=.5, identity_refresh_seconds=5)
        print(f"[pet_guard] {message}", flush=True)
        zone = tuple(round(n * size) for n, size in zip(bounds, (camera_width, camera_height)*2))
        approach = None
        if margin:
            l, t, r, b = zone
            dx, dy = round(camera_width*margin), round(camera_height*margin)
            approach = (max(0, l-dx), max(0, t-dy), min(camera_width, r+dx), min(camera_height, b+dy))
        l, t, r, b = zone
        dx, dy = round(camera_width*policy['warning_margin']), round(camera_height*policy['warning_margin'])
        zone = (max(0,l-dx), max(0,t-dy), min(camera_width,r+dx), min(camera_height,b+dy))
        if approach:
            approach = tuple(fn(a,b) for fn,a,b in zip((min,min,max,max), approach, zone))
        guard = Guard(sounds, approach, policy['entry_frames'], policy['exit_frames'],
                      policy['retry_seconds'], policy['identity_refresh_seconds'],
                      policy.get('disappearance_seconds', 3), policy.get('disappearance_frames', 8))
        print('[pet_guard] Early identification bounds:', approach, flush=True)
        armed = False
        capture_until = 0
        unlock_at = 0
        hardware = HardwareIO()
        last_frame = last_error = started
        stalled = False
        request = playback = None
        stop = threading.Event()
        speaker = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        network = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        previous = None
        detector_status = (
            "YOLO已加载 · 仅显示 cat/dog"
            if detector.model is not None
            else f"YOLO未加载 · {detector.error}"
        )
        next_overlay = 0.0
        print("[pet_guard] Guard OFF; zone:", zone, flush=True)
        LOG.info('Preview started; guard off')

        def show_ui(state):
            layer.show(overlay(image, layer.format(), *state))
            return True

        try:
            while not app.need_exit():
                now = time.monotonic()
                if playback and playback.done():
                    success = not playback.exception() and playback.result() is True
                    guard.audio_finished(success, now)
                    if not success:
                        message = 'Speaker error: check WAV files'
                        print('[pet_guard]', message, flush=True)
                    playback = None
                touch_state = hardware.call('touch', touch.read)
                x, y, down = touch_state if touch_state is not None else (0, 0, pressed)
                tapped = down and not pressed and HEIGHT - 70 <= y < HEIGHT - 12 and 0 <= x < WIDTH
                pressed = down
                if tapped:
                    if x < 213 and not playback and not armed:
                        playback = speaker.submit(play_audio, audio, SOUND, volume, stop)
                    elif not config or not key or detector.model is None:
                        message = 'Check pets.json, policy.json, prompt/key'
                    elif x >= 426:
                        if not armed:
                            if playback:
                                message = 'Wait for audio'
                                continue
                            try:
                                for pair in sounds.values():
                                    for path in pair:
                                        wav_pcm(path)
                            except Exception as error:
                                message = 'Check sounds/ WAV files'
                                print('[pet_guard]', message, error, flush=True)
                                hardware.call('overlay', show_ui, (message, False, detector_status, armed))
                                continue
                        armed = not armed
                        stop.set()
                        stop = threading.Event()
                        guard.reset_session()
                        capture_until = 0
                        message = 'Guard ON' if armed else 'Guard OFF'
                        LOG.info(message)
                    elif (x >= 213 and not armed and not request
                          and not capture_until and now >= unlock_at):
                        capture_until = now + 2
                        message = '已收到 · 正在寻找宠物 (2s)'
                        LOG.info('Manual tap accepted')
                        print('[pet_guard] Identify tap accepted', flush=True)
                        state = message, playback is not None, detector_status, armed, '寻找中'
                        if hardware.call('overlay', show_ui, state):
                            previous = state
                    next_overlay = 0
                if capture_until and now >= capture_until:
                    capture_until = 0
                    unlock_at = now + 1
                    message = '未检测到宠物 · 未调用 API'
                    LOG.info('Search expired; no API call')
                frame = hardware.call('camera', cam.read, block=False)
                if frame is not None:
                    if stalled:
                        LOG.info('Camera recovered')
                        stalled = False
                    last_frame = now
                    detections = []
                    try:
                        local_start = time.perf_counter()
                        detections = detector.detect(frame)
                        visible = guard.update(detections, now, zone)
                        local_ms = (time.perf_counter() - local_start) * 1000
                        detector_status = detector.error or f'YOLO: {len(detections)}   Tracks: {len(visible)}   Inside: {sum(p.inside for p in visible)}'
                        # Don't hold every visible pet's result for a missing track.
                        if request and request.done():
                            completed = request
                            request = None
                            try:
                                results, status = completed.result()
                            except Exception as error:
                                LOG.error('API worker failed: %s', type(error).__name__)
                                results, status = [], 'API worker failed'
                            finally:
                                del completed
                            LOG.info('Scene finished count=%d elapsed=%.1fs', len(results), now-sent)
                            guard.api_outcome(status, now)
                            # A fresh cloud sighting contradicts disappearance even
                            # when it cannot be assigned to a current YOLO track.
                            for name, _, _ in results:
                                if name in guard.awaiting_exit or name == 'unknown':
                                    if name == 'unknown':
                                        guard.absence.clear()
                                    else:
                                        guard.absence.pop(name, None)
                            timing(f'capture_to_result={now-sent:.3f}s')
                            if not automatic:
                                unlock_at = now + 1
                            matches = match_scene(results, original_boxes, camera_width, camera_height)
                            for target, visit, index in targets:
                                name = matches.get(index, 'unknown')
                                if guard.accept(target, visit, sent, now, name, automatic):
                                    if automatic and name == 'unknown':
                                        target.retry = now + guard.retry_seconds
                                    visibility = '' if target in visible else ' (retained track; audio waits for visibility)'
                                    print(f'[pet_guard] #{target.number} matched: {name}{visibility}', flush=True)
                                else:
                                    reason = guard.rejection(target, visit, sent, now, name, automatic)
                                    print(f'[pet_guard] #{target.number} snapshot only: {reason or "not visible"}', flush=True)
                            for _, detail, center in results:
                                print('[pet_guard] Scene:', detail, center, flush=True)
                            summary = ' | '.join(name for name, _, _ in results)
                            if len(results) == 1:
                                summary = results[0][1]
                            message = '快照: ' + (summary or status)
                            next_overlay = 0
                        # Queue a ready cue before encoding another animal's frame.
                        if armed and playback is None:
                            cue = guard.cue(visible, now)
                            if cue:
                                name, path = cue
                                message = f'{name}: {path.name}'
                                print('[pet_guard]', message, flush=True)
                                try:
                                    playback = speaker.submit(play_audio, audio, path, volume, stop, time.perf_counter())
                                except Exception:
                                    guard.audio_finished(False, now)
                                    raise
                        candidates = []
                        manual = bool(capture_until and detections)
                        if armed and not request:
                            candidates = guard.candidates(visible, now)
                        if not request and (manual or candidates):
                            automatic = armed
                            capture_until = 0
                            sent = submitted = now
                            # Freeze the box geometry before the tracks move. Track.update
                            # stores the exact detection dictionary from this frame.
                            original_boxes = [dict(box) for box in detections]
                            indices = {id(box): i for i, box in enumerate(detections)}
                            targets = [(p, p.visit, indices[id(p.box)]) for p in (candidates if armed else visible)]
                            if armed:
                                guard.next_request = now + guard.retry_seconds
                                for pet in candidates:
                                    pet.attempts += 1
                            try:
                                encode_start = time.perf_counter()
                                jpeg = snapshot(frame)
                                timing(f'yolo_track={local_ms:.1f}ms jpeg={(time.perf_counter()-encode_start)*1000:.1f}ms '
                                       f'bytes={len(jpeg)} inside={[p.number for p in candidates if p.inside]} '
                                       f'approach={[p.number for p in candidates if not p.inside]}')
                                request = network.submit(identify, jpeg, key, config)
                                del jpeg
                                message = 'API 全图识别中'
                                LOG.info('Full frame submitted boxes=%d', len(detections))
                                print('[pet_guard]', message, flush=True)
                            except Exception as error:
                                LOG.error('Frame submission failed: %s', type(error).__name__)
                                message = '截图失败 · 请重试'
                                unlock_at = now + 1
                            next_overlay = 0
                        draw_detections(frame, visible, image, zone)
                    except Exception as error:
                        guard.absence.clear()
                        detector_status = f'Frame error: {type(error).__name__}'
                        if now - last_error >= 2:
                            LOG.warning(detector_status)
                            print('[pet_guard]', detector_status, flush=True)
                            last_error = now
                    try:
                        hardware.call('display', screen.show, frame, image.Fit.FIT_FILL)
                    finally:
                        del frame
                else:
                    guard.absence.clear()
                    if not stalled and now - last_frame > 2:
                        stalled = True
                        LOG.warning('No camera frames for 2s')
                        detector_status = 'Camera: no frames'
                    time.sleep(0.005)
                if now >= next_overlay:
                    label = '自动模式' if armed else '识别宠物'
                    if capture_until:
                        label = '寻找中'
                    elif request:
                        label = f'识别中 {int(now-submitted)}s'
                    elif not armed and now < unlock_at:
                        label = '请稍候'
                    state = message, playback is not None, detector_status, armed, label
                    if state != previous:
                        if hardware.call('overlay', show_ui, state):
                            previous = state
                    next_overlay = now + 0.2
            LOG.info('MaixPy requested exit (app.need_exit)')
        finally:
            stop.set()
            guard.reset_session()
            print(
                f"[pet_guard] stopped after {time.monotonic() - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    start()