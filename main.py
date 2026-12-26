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
import tempfile
from math import isfinite
from email.utils import parsedate_to_datetime
from collections import deque
from functools import lru_cache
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
HEADER_HEIGHT = 40
DRAW_BOTTOM = 420
BUTTON_TOP = 430
BUSY = Path("/maixapp/modelbest/run/busy")
BUSY_OWNER = Path("/tmp/pet_guard.busy.owner")
MODEL = Path(os.getenv("PET_GUARD_MODEL", "/root/models/yolo11n.mud"))
MIN_SCORE = 0.45
TRACK_LOW_SCORE = 0.10
TARGETS = {"cat", "dog"}
DATA = Path("/root/.local/share/pet_guard")
VLM = "MiniCPM-V-4.7-35B-A3B"
APPROACH_TTL = 12
TRACK_RETENTION = 1.0
MAX_DETECTIONS = 16
MAX_TRACKS = 32


def process_health():
    """Read only kernel memory counters, never environment or request data."""
    values = {}
    try:
        for line in Path('/proc/self/status').read_text().splitlines():
            field = line.split(':', 1)[0]
            if field in ('VmRSS', 'VmHWM', 'Threads'):
                values[field] = line.split(':', 1)[1].strip()
        for line in Path('/proc/meminfo').read_text().splitlines():
            if line.startswith('MemAvailable:'):
                values['MemAvailable'] = line.split(':', 1)[1].strip()
    except OSError:
        pass
    return values


def error_location(error):
    tb = error.__traceback__
    while tb and tb.tb_next:
        tb = tb.tb_next
    return f'{type(error).__name__} {tb.tb_frame.f_code.co_name}:{tb.tb_lineno}' if tb else type(error).__name__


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
        LOG.info('Starting v0.9.0 health=%s', process_health())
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
    # Editable configuration lives in the project-local config directory.
    root = Path(__file__).resolve().parent
    config_root = root / 'config'
    pet_file = config_root / 'pets.local.json'
    if not pet_file.is_file():
        pet_file = config_root / 'pets.json'
    settings = json.loads(pet_file.read_text(encoding="utf-8"))
    pets = settings['pets']
    print(f'[pet_guard] Pet profiles: {pet_file.name}', flush=True)
    settings = json.loads((config_root / 'policy.json').read_text(encoding='utf-8'))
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
                path = root / 'sounds' / filename
                if not path.is_file() and pet_file.name == 'pets.local.json':
                    fallback = 'unauthorized_entry.wav' if field == 'enter_wav' else 'approved_exit.wav'
                    print(f'[pet_guard] {name}: missing {filename}; using generic {fallback}', flush=True)
                    path = root / 'sounds' / fallback
                paths.append(path)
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
                    disappearance_seconds=1.5, disappearance_frames=8,
                    min_request_interval_seconds=3.0, max_requests_per_minute=12)
    for field, default in defaults.items():
        value = policy.get(field, default)
        limit = {'warning_margin': (0,.2), 'retry_seconds': (.25,60),
                 'identity_refresh_seconds': (1,60), 'disappearance_seconds': (1,30),
                 'disappearance_frames': (2,120), 'min_request_interval_seconds': (.5,120),
                 'max_requests_per_minute': (1,120)}.get(field, (1,10))
        if type(value) not in (int, float) or not limit[0] <= value <= limit[1]:
            raise ValueError('Invalid policy setting')
        if (field.endswith('_frames') or field == 'max_requests_per_minute') and type(value) is not int:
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


def retry_after_seconds(value):
    try:
        seconds = float(value)
        if not isfinite(seconds):
            return None
    except (TypeError, ValueError):
        try:
            seconds = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError):
            return None
    return max(0, seconds)


@lru_cache(maxsize=1)
def tls_context():
    return ssl.create_default_context()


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
        conn = http.client.HTTPSConnection("api.modelbest.cn", timeout=15, context=tls_context())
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
                    if response.status == 429:
                        delay = retry_after_seconds(response.getheader('Retry-After'))
                        if delay is not None:
                            status += f' retry_after={delay:.1f}'
                    print(f'[pet_guard] MAP: {status}', flush=True)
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
    from maix import err
    pcm = wav_pcm(path)
    player = audio.Player(sample_rate=24000, channel=1, block=True)
    actual_volume = player.volume(volume)
    print(f'[pet_guard] Audio start: {path.name} volume={actual_volume} duration={len(pcm)/48000:.2f}s', flush=True)
    for offset in range(0, len(pcm), 1920):
        if stop.is_set():
            player.reset()
            return False
        result = player.play(pcm[offset:offset + 1920])
        if result != err.Err.ERR_NONE:
            player.reset()
            raise RuntimeError(f'Audio write failed with status {result}')
        if offset == 0 and queued is not None:
            timing(f'queue_to_first_audio_write={time.perf_counter()-queued:.3f}s')
    # Keep the player alive while the final buffered audio drains.
    completed = not stop.wait(0.25)
    print(f'[pet_guard] Audio {"completed" if completed else "interrupted"}: {path.name}', flush=True)
    return completed


class ZoneEditor:
    """Touch coordinates are screen pixels; saved coordinates are normalized."""
    def __init__(self, path):
        self.path = path
        self.ready = False
        self.drawing = False
        self.anchor = None
        self.rect = None
        self.was_down = False
        self.bounds = None
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            bounds = data['zone']
            if (data.get('zone_defined') is True and len(bounds) == 4 and
                    0 <= bounds[0] < bounds[2] <= 1 and 0 <= bounds[1] < bounds[3] <= 1):
                self.bounds = bounds
                self.ready = True
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def begin(self):
        self.drawing = True
        self.anchor = self.rect = None
        self.was_down = True  # Don't treat the activating button as a drag.

    def cancel(self):
        self.drawing = False
        self.anchor = self.rect = None

    def touch(self, x, y, down):
        if down and not self.was_down and 0 <= x < WIDTH and HEADER_HEIGHT <= y <= DRAW_BOTTOM:
            self.anchor = (x, y)
            self.rect = None
        if self.anchor and down:
            x, y = max(0, min(WIDTH-1, x)), max(HEADER_HEIGHT, min(DRAW_BOTTOM, y))
            ax, ay = self.anchor
            self.rect = (min(ax,x), min(ay,y), max(ax,x), max(ay,y))
        if self.was_down and not down and self.anchor:
            self.anchor = None
            if self.rect is None or self.rect[2]-self.rect[0] < 32 or self.rect[3]-self.rect[1] < 32:
                self.rect = None
        self.was_down = down

    def save(self):
        if self.anchor or self.rect is None:
            raise ValueError('Draw a rectangle first')
        data = json.loads(self.path.read_text(encoding='utf-8'))
        bounds = [n / size for n, size in zip(self.rect, (WIDTH,HEIGHT,WIDTH,HEIGHT))]
        data.update(zone=bounds, zone_defined=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, delete=False) as f:
                temp = f.name
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write('\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.path)
        finally:
            if temp and os.path.exists(temp):
                os.unlink(temp)
        self.bounds = bounds
        self.ready = True
        self.cancel()
        return bounds


def zone_geometry(bounds, width, height, margin, policy):
    l,t,r,b = (round(n*s) for n,s in zip(bounds, (width,height,width,height)))
    dx, dy = round(width*policy['warning_margin']), round(height*policy['warning_margin'])
    zone = (max(0,l-dx), max(0,t-dy), min(width,r+dx), min(height,b+dy))
    approach = None
    if margin:
        dx,dy = round(width*margin), round(height*margin)
        approach = (min(zone[0],max(0,l-dx)), min(zone[1],max(0,t-dy)),
                    max(zone[2],min(width,r+dx)), max(zone[3],min(height,b+dy)))
    return zone, approach


def overlay(image, fmt, message, playing, detector_status, armed, api_status='API 就绪',
            editor_state=(False, False, None)):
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

    canvas.draw_rect(0, 0, WIDTH, HEADER_HEIGHT, dark, -1)
    title = '绘制中 · 拖动后确认' if editor_state[1] else ('看守中' if armed else '待机')
    canvas.draw_string(8, 8, title, mint, font='pet', wrap=False)
    canvas.draw_string(300, 8, api_status, mint, font='pet', wrap=False)
    ready, drawing, rect = editor_state
    labels = ('重置区域' if ready else '绘制区域',
              '停止看守' if armed else ('开始看守' if ready else '请先绘制'))
    if drawing:
        labels = ('重新绘制', '确认区域' if rect else '拖动绘制', '取消绘制')
    for i, label in enumerate(labels):
        fill = green if i == 1 else dark
        if i == 1 and not ready and not drawing:
            fill = image.Color.from_rgb(70,70,70)
        if drawing and i == 0:
            fill = image.Color.from_rgb(172,87,8)
        if drawing and i == 1:
            fill = green if rect else image.Color.from_rgb(70,70,70)
        if drawing and i == 2:
            fill = dark
        count = len(labels)
        width = WIDTH // count
        canvas.draw_rect(4 + i * width, BUTTON_TOP, width-8, 48, fill, -1)
        canvas.draw_string(i*width+width//2-len(label)*11, BUTTON_TOP+12, label, mint, font='pet', wrap=False)
    if drawing:
        cyan = image.Color.from_rgb(30,235,255)
        canvas.draw_rect(2,HEADER_HEIGHT,WIDTH-4,DRAW_BOTTOM-HEADER_HEIGHT,cyan,2)
        if rect:
            l,t,r,b = rect
            canvas.draw_rect(l,t,r-l,b-t,cyan,3)
            for x,y in ((l,t),(r,t),(l,b),(r,b)):
                canvas.draw_rect(x-4,y-4,8,8,cyan,-1)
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
        except (TypeError, ValueError, OverflowError):
            return None
        if not isfinite(score) or not 0 <= score <= 1 or w <= 0 or h <= 0:
            return None
        label = self.labels[class_id] if 0 <= class_id < len(self.labels) else str(class_id)
        return dict(label=label.lower(), score=score, x=x, y=y, w=w, h=h)

    def detect(self, frame):
        if self.model is None:
            return []
        found = self.model.detect(frame, conf_th=TRACK_LOW_SCORE, iou_th=0.45)
        results = []
        for item in found or []:
            result = self._result(item)
            if result and result["score"] >= TRACK_LOW_SCORE and result["label"] in TARGETS:
                result = clipped_box(result, frame.width(), frame.height())
                if result:
                    results.append(result)
        return sorted(results, key=lambda box: box['score'], reverse=True)[:MAX_DETECTIONS]


def clipped_box(box, width, height):
    x, y = max(0, box['x']), max(0, box['y'])
    right, bottom = min(width, box['x']+box['w']), min(height, box['y']+box['h'])
    if right <= x or bottom <= y:
        return None
    return dict(box, x=x, y=y, w=right-x, h=bottom-y)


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


def decisive_best(scores):
    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    if not ranked or ranked[0][1] < .25:
        return None
    if len(ranked) > 1 and ranked[0][1]-ranked[1][1] < .12:
        return None
    return ranked[0][0]


class NativeByteTracker:
    """MaixPy's native ByteTrack handles motion prediction and association.

    Only map an updated native track back to a uniquely supported input box.
    Lost/predicted positions never become zone observations. Cat and dog use a
    single association class so a flickering species label cannot split an ID.
    """
    def __init__(self, module=None):
        if module is None:
            from maix import tracker as module
        self.module = module
        self.reset()

    def reset(self):
        self.engine = self.module.ByteTracker(
            max_lost_buff_num=30, track_thresh=MIN_SCORE,
            high_thresh=MIN_SCORE, match_thresh=0.8, max_history=2)

    def update(self, boxes):
        objects = [self.module.Object(b['x'], b['y'], b['w'], b['h'], 0, b['score']) for b in boxes]
        native = self.engine.update(objects)
        current = []
        for item in native:
            if item.lost or not item.history:
                continue
            latest = item.history[-1]
            rect = dict(x=latest.x, y=latest.y, w=latest.w, h=latest.h)
            current.append((int(item.id), rect))
        scores = [[overlap(rect, b) for b in boxes] for _, rect in current]
        assignments = []
        for i, (number, _) in enumerate(current):
            j = decisive_best(scores[i])
            if j is None:
                continue
            if decisive_best([row[j] for row in scores]) != i:
                continue
            assignments.append((number, j))
        return assignments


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
                self.candidate = 'unknown'
                self.last_evidence = None
                self.first_inside = None
                if not self.warned:
                    self.name = 'unknown'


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

    def update(self, boxes, now, zone):
        if self.last_processed is not None and now-self.last_processed > .5:
            self.absence.clear()  # No elapsed-camera-stall credit.
            self.zone_clear_since = None
            self.zone_clear_frames = 0
        self.last_processed = now
        # This is a scene-level exit observation, not an identity transfer.
        # Require a nonempty scene; empty scenes retain the longer absence rule.
        if boxes and not any(touches_zone(box, zone, 8) for box in boxes):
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
        visible = []
        for number, i in assignments:
            box = boxes[i]
            pet = by_id.get(number)
            if pet is None:
                pet = Track(number, box, now)
                LOG.info('New track=%d existing=%d', pet.number, len(old))
            if any(i != k and overlap(box, other) > 0.35 for k, other in enumerate(boxes)):
                # Keep native continuity, but invalidate personalized evidence.
                pet.name = pet.candidate = 'unknown'
                pet.last_evidence = None
                pet.visit += 1
                continue
            if box['score'] < MIN_SCORE:
                # ByteTrack may rescue the ID with this detection, but it is
                # insufficient evidence for zone decisions or cloud association.
                continue
            pet.update(box, now, zone, self.approach, self.entry_frames, self.exit_frames)
            visible.append(pet)
        missing = [p for p in old if p not in visible]
        for p in missing:
            p.streak = 0
            p.clear_frames = 0
            p.first_clear = None
            p.near_frames = 0
            if not p.inside:
                p.first_inside = None
        self.tracks = (visible + missing)[:MAX_TRACKS]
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
        if now < self.request_deadline(now):
            return []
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
        if status and status != 'No pets':
            self.scene_failures += 1
            delay = min(60, 2 ** min(self.scene_failures, 6))
            if status.startswith('HTTP 429'):
                delay = min(300, 30 * 2 ** min(self.scene_failures-1, 4))
                if 'retry_after=' in status:
                    supplied = retry_after_seconds(status.split('retry_after=')[-1])
                    if supplied is not None:
                        delay = max(delay, supplied)
            self.scene_retry = now + delay
            print(f'[pet_guard] {status}; API cooldown {delay:.1f}s', flush=True)
        else:
            self.scene_failures = 0
            self.scene_retry = 0

    def observe_scene(self, results, captured, now):
        if now-captured > 12:
            return
        for name, _, _ in results:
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
    if zone:
        l, t, r, b = zone
        frame.draw_rect(l, t, r-l, b-t, image.Color.from_rgb(255, 208, 30), 2)
    for pet in tracks:
        item = pet.box
        x, y, w, h = item["x"], item["y"], item["w"], item["h"]
        color = image.Color.from_rgb(60, 220, 120) if item["label"] == "cat" else image.Color.from_rgb(255, 90, 70)
        frame.draw_rect(x, y, w, h, color, 3)
        # Boxes at the edge may be narrower than the center marker.
        mw, mh = min(6,w), min(5,h)
        frame.draw_rect(x+(w-mw)//2, y+h-mh, mw, mh, color, -1)
        state = 'ZONE' if pet.present else 'OUT'
        text = f'#{pet.number} {pet.name} {state} {item["score"]:.2f}'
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
        editor = ZoneEditor(Path(__file__).resolve().parent / 'config/policy.json')
        if editor.ready:
            bounds = editor.bounds
        zone, approach = zone_geometry(bounds, camera_width, camera_height, margin, policy)
        guard = Guard(sounds, approach, policy['entry_frames'], policy['exit_frames'],
                      policy['retry_seconds'], policy['identity_refresh_seconds'],
                      policy.get('disappearance_seconds', 1.5), policy.get('disappearance_frames', 8),
                      policy.get('min_request_interval_seconds', 3),
                      policy.get('max_requests_per_minute', 12))
        print('[pet_guard] Early identification bounds:', approach, flush=True)
        armed = False
        hardware = HardwareIO()
        last_frame = last_error = last_health = started
        frames_since_health = 0
        stage = 'startup'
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
                if now-last_health >= 10:
                    LOG.info('Heartbeat fps=%.1f tracks=%d api=%s audio=%s guard=%s health=%s',
                             frames_since_health/(now-last_health), len(guard.tracks),
                             request is not None, playback is not None, armed, process_health())
                    if guard.awaiting_exit:
                        detail = (f'pending={list(guard.awaiting_exit)} '
                                  f'visible={[(p.number,p.name,p.inside,p.present,p.clear_frames) for p in guard.last_visible]} '
                                  f'ambiguous_or_unknown={guard.unresolved} '
                                  f'absence={[(n,round(now-t,2),c) for n,(t,c) in guard.absence.items()]} '
                                  f'audio_busy={guard.audio_inflight is not None}')
                        LOG.info('Exit wait %s', detail)
                        print('[pet_guard] Exit wait:', detail, flush=True)
                    last_health, frames_since_health = now, 0
                if playback and playback.done():
                    success = not playback.exception() and playback.result() is True
                    guard.audio_finished(success, now)
                    if not success:
                        message = 'Speaker error: check WAV files'
                        print('[pet_guard]', message, flush=True)
                    playback = None
                stage = 'touch'
                touch_state = hardware.call('touch', touch.read)
                x, y, down = touch_state if touch_state is not None else (0, 0, pressed)
                tapped = down and not pressed and BUTTON_TOP <= y < HEIGHT and 0 <= x < WIDTH
                pressed = down
                if editor.drawing:
                    editor.touch(x,y,down)
                    if tapped:
                        if x < 213:
                            editor.begin()
                        elif x >= 426:
                            editor.cancel()
                            message = '已取消绘制'
                        elif editor.rect and not editor.anchor:
                            try:
                                bounds = editor.save()
                                zone, guard.approach = zone_geometry(bounds, camera_width, camera_height, margin, policy)
                                guard.reset_session()
                                message = '区域已保存 · 可以开始看守'
                            except (OSError, ValueError):
                                message = '保存失败 · 请检查 config/policy.json'
                        next_overlay = 0
                    tapped = False
                if tapped:
                    if x < WIDTH//2:
                        if armed or request or playback:
                            message = '请先停止看守并等待识别/播放结束'
                        else:
                            editor.begin()
                            message = '拖动矩形后点击确认 · 小区域请重画'
                    elif not config or not key or detector.model is None:
                        message = 'Check pets.json, policy.json, prompt/key'
                    elif x >= WIDTH//2:
                        if not armed:
                            if not editor.ready:
                                message = '请先绘制并确认区域'
                                next_overlay = 0
                                continue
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
                        message = 'Guard ON' if armed else 'Guard OFF'
                        LOG.info(message)
                    next_overlay = 0
                stage = 'camera'
                frame = hardware.call('camera', cam.read, block=False)
                if frame is not None:
                    frames_since_health += 1
                    if stalled:
                        LOG.info('Camera recovered')
                        stalled = False
                    last_frame = now
                    detections = []
                    try:
                        local_start = time.perf_counter()
                        stage = 'YOLO'
                        detections = detector.detect(frame)
                        stage = 'tracking'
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
                            if generation != guard.generation:
                                LOG.info('Obsolete session response ignored')
                                results, status = [], '旧会话结果已忽略'
                            # A fresh cloud sighting contradicts disappearance even
                            # when it cannot be assigned to a current YOLO track.
                            guard.observe_scene(results, sent, now)
                            timing(f'capture_to_result={now-sent:.3f}s')
                            matches = match_scene(results, original_boxes, camera_width, camera_height)
                            for target, visit, index in targets:
                                if generation != guard.generation or status not in ('', 'No pets'):
                                    continue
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
                            message = status if status and status != 'No pets' else '快照: ' + (summary or status)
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
                        if armed and not request:
                            candidates = guard.candidates(visible, now)
                        if armed and not request and candidates and guard.begin_request(now):
                            generation = guard.generation
                            automatic = armed
                            sent = submitted = now
                            # Freeze the box geometry before the tracks move. Track.update
                            # stores the exact detection dictionary from this frame.
                            original_boxes = [dict(box) for box in detections]
                            indices = {id(box): i for i, box in enumerate(detections)}
                            targets = [(p, p.visit, indices[id(p.box)]) for p in visible]
                            if armed:
                                for pet in candidates:
                                    pet.attempts += 1
                            try:
                                encode_start = time.perf_counter()
                                stage = 'JPEG'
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
                            next_overlay = 0
                        if not editor.drawing:
                            stage = 'drawing'
                            draw_detections(frame, visible, image, zone if editor.ready else None)
                    except Exception as error:
                        guard.absence.clear()
                        guard.zone_clear_since = None
                        guard.zone_clear_frames = 0
                        detector_status = f'Frame error: {type(error).__name__}'
                        if now - last_error >= 2:
                            LOG.warning('Frame failure stage=%s location=%s', stage, error_location(error))
                            print('[pet_guard]', detector_status, flush=True)
                            last_error = now
                    try:
                        stage = 'display'
                        hardware.call('display', screen.show, frame, image.Fit.FIT_FILL)
                    finally:
                        del frame
                else:
                    guard.absence.clear()
                    guard.zone_clear_since = None
                    guard.zone_clear_frames = 0
                    if not stalled and now - last_frame > 2:
                        stalled = True
                        LOG.warning('No camera frames for 2s')
                        detector_status = 'Camera: no frames'
                    time.sleep(0.005)
                if now >= next_overlay:
                    label = 'API 就绪' if armed else 'API 待机'
                    if request:
                        label = f'API 识别 {int(now-submitted)}s'
                    elif now < guard.scene_retry:
                        label = f'API重试 {int(guard.scene_retry-now)+1}s'
                    elif now < guard.request_deadline(now):
                        label = f'API冷却 {int(guard.request_deadline(now)-now)+1}s'
                    state = (message, playback is not None, detector_status, armed, label,
                             (editor.ready, editor.drawing, editor.rect))
                    if state != previous:
                        if hardware.call('overlay', show_ui, state):
                            previous = state
                    next_overlay = now + 0.2
            LOG.info('MaixPy requested exit (app.need_exit)')
        finally:
            stop.set()
            guard.reset_session()
            LOG.info('Loop ending stage=%s health=%s', stage, process_health())
            print(
                f"[pet_guard] stopped after {time.monotonic() - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    start()