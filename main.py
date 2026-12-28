"""Pet Guard: multi-pet tracking and opt-in zone monitoring.

The YOLO model is optional during startup. If it is not installed at the
configured path, the camera/speaker smoke test continues and the overlay shows
that local detection is unavailable.
"""

import base64
import faulthandler
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import socket
from socketserver import TCPServer
import json
import html
import re
import hashlib
import io
import logging
import signal
from logging.handlers import RotatingFileHandler
import os
import ssl
import threading
import tempfile
from math import isfinite, isqrt
from email.utils import parsedate_to_datetime
from collections import deque
from functools import lru_cache
import time
import wave
from contextlib import ExitStack, contextmanager
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def new_statistics():
    # Resolve against the executing file (not the IDE's working directory),
    # after startup diagnostics are available.
    import importlib.util
    helper = Path(__file__).resolve().with_name('guard_stats.py')
    if not helper.is_file():
        helper = DATA / 'dashboard/guard_stats.py'
    if not helper.is_file():
        message = f'Missing statistics helper: sync guard_stats.py to {helper}'
        print(f'[pet_guard] {message}', flush=True)
        LOG.error(message)
        raise FileNotFoundError(message)
    spec = importlib.util.spec_from_file_location('guard_stats', helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Statistics(DATA/'statistics/events.jsonl')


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
SINGLE_PET_CONFIDENCE = 0.90
TRACK_LOW_SCORE = 0.10
TARGETS = {"cat", "dog"}
DATA = Path("/root/.local/share/pet_guard")


def load_language(root):
    directory = root/'config'
    try:
        language = json.loads((directory/'policy.json').read_text(encoding='utf-8')).get('language')
    except (OSError,ValueError,AttributeError):
        language = None
    language = 'en' if language == 'en' else 'zh'
    path = directory/'i18n.json'
    if not path.is_file():
        path = DATA/'dashboard/i18n.json'
    catalog = json.loads(path.read_text(encoding='utf-8'))
    selected = catalog.get(language, {})
    return language, {key: selected.get(key) or default for key, default in catalog['zh'].items()}


LANGUAGE, STRINGS = load_language(Path(__file__).resolve().parent)


def tr(key, **values):
    return STRINGS[key].format(**values)


def localized_page(source):
    strings = json.dumps(STRINGS,ensure_ascii=False).replace('<', r'\u003c')
    page = re.sub(r'{{(\w+)}}',lambda m: html.escape(tr(m[1])),source)
    return page.replace('@@LANG@@', LANGUAGE).replace('@@STRINGS@@',strings).encode('utf-8')
VLM = "MiniCPM-V-4.7-35B-A3B"
APPROACH_TTL = 12
TRACK_RETENTION = 1.0
MAX_DETECTIONS = 16
MAX_TRACKS = 32
PROFILE_LOCK = threading.RLock()
PROFILE_REV = 0


def media_file(root, folder, name):
    if not isinstance(name,str) or not name or Path(name).name != name or name in ('.','..'):
        return None
    for base in (DATA/'media'/folder, root/folder):
        p = base/name
        if not p.is_symlink() and p.is_file() and p.resolve().parent == base.resolve():
            return p
    return None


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


def dashboard_profiles(root):
    """Allowlist only configured pet images. Never accept filenames from HTTP."""
    profiles, avatars = {}, {}
    try:
        pets = json.loads(profile_path(root).read_text(encoding='utf-8'))['pets']
        for p in pets:
            name = p['name']
            if not isinstance(name, str) or not name.strip() or name.casefold() == 'unknown':
                continue
            profile = profiles[name] = {'species':p.get('species',''), 'avatar':None}
            files = [p['avatar']] if p.get('avatar') else [name+ext for ext in ('.jpg','.png','.jpeg')]
            for file in files:
                if not isinstance(file,str) or Path(file).name != file:
                    continue
                path = media_file(root,'pet_images',file)
                mime = {'.jpg':'image/jpeg','.jpeg':'image/jpeg','.png':'image/png'}.get(Path(file).suffix.lower())
                if mime and path:
                    route = '/avatars/' + hashlib.sha256(file.encode()).hexdigest()[:24]
                    avatars[route] = (path, mime)
                    profile['avatar'] = route
                    break
    except (OSError, ValueError, KeyError, TypeError):
        LOG.warning('Could not load dashboard profiles')
    return profiles, avatars


class LanPageHandler(BaseHTTPRequestHandler):
    def editor_error(self, status, message):
        # HTTP reason phrases cannot carry Chinese; use a UTF-8 JSON body.
        body = json.dumps({'error': message}, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Content-Length',str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        route = self.path.split('?',1)[0]
        if route == '/':
            body, mime = self.server.page, 'text/html; charset=utf-8'
        elif route == '/api/guard-state':
            with self.server.stats.lock:
                body = json.dumps({'armed': self.server.stats.active is not None}).encode()
            mime = 'application/json; charset=utf-8'
        elif route == '/api/stats':
            try:
                report = self.server.stats.report()
                with PROFILE_LOCK:
                    self.server.refresh_profiles()
                    report['profiles'] = self.server.profiles
                for group in [report, *report['sessions']]:
                    group['pets'].pop('unknown', None)
                    group.pop('events', None)
                body = json.dumps(report,ensure_ascii=False).encode()
            except OSError:
                self.send_error(503); return
            mime = 'application/json; charset=utf-8'
        elif route == '/settings':
            body, mime = self.server.page, 'text/html; charset=utf-8'
        elif route == '/api/pets':
            try:
                with PROFILE_LOCK:
                    pets, revision = web_profiles(self.server.root)
                    body = json.dumps(dict(pets=pets,revision=revision,armed=self.server.stats.active is not None,
                                           media=media_choices(self.server.root))).encode()
                mime = 'application/json; charset=utf-8'
            except (OSError,ValueError,KeyError):
                self.send_error(503); return
        elif route.startswith('/avatars/'):
            with PROFILE_LOCK:
                self.server.refresh_profiles()
                entry = self.server.avatars.get(route)
            if not entry:
                self.send_error(404); return
            path, mime = entry
            try:
                if media_file(self.server.root,'pet_images',path.name) != path:
                    raise ValueError()
                with path.open('rb') as photo:
                    body = photo.read(2*1024*1024 + 1)
                signature = b'\x89PNG\r\n\x1a\n' if mime == 'image/png' else b'\xff\xd8\xff'
                if len(body) > 2*1024*1024 or not body.startswith(signature):
                    raise ValueError()
            except (OSError, ValueError):
                self.send_error(404); return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'private, max-age=300' if mime.startswith('image/') else 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(body)

    do_HEAD = do_GET

    def do_POST(self):
        if self.path not in ('/api/reset','/api/pets','/api/media'):
            self.send_error(404); return
        # No PIN. Require browser same-origin JSON, not a cross-site form.
        upload = self.path == '/api/media'
        if (self.headers.get('Origin') != 'http://' + self.headers.get('Host','')
                or self.headers.get_content_type() != ('application/octet-stream' if upload else 'application/json')):
            self.send_error(403); return
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= (2*1024*1024 if upload else 65536 if self.path == '/api/pets' else 128):
                raise ValueError()
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError()
            if self.path != '/api/reset':
                with PROFILE_LOCK, self.server.stats.lock:
                    if self.server.stats.active is not None:
                        self.editor_error(409,tr('stopEdit')); return
                    if upload:
                        reply = dict(filename=store_media(raw,self.headers.get('X-Pet-Media','')))
                    else:
                        payload = json.loads(raw)
                        pets, rev = web_profiles(self.server.root)
                        if not isinstance(payload,dict) or rev != payload.get('revision'):
                            self.editor_error(409,tr('conflict')); return
                        updated = validate_profiles(payload.get('pets'), self.server.root)
                        save_managed_profiles(updated)
                        reply = dict(revision=web_profiles(self.server.root)[1])
                body = json.dumps(reply).encode()
                self.send_response(200); self.send_header('Content-Type','application/json'); self.send_header('Content-Length',str(len(body)))
                self.end_headers(); self.wfile.write(body); return
            payload = json.loads(raw)
            if not isinstance(payload, dict) or payload.get('confirm') is not True:
                raise ValueError()
        except (TypeError, ValueError, KeyError, wave.Error, EOFError) as error:
            self.editor_error(400, str(error) if isinstance(error,ProfileError) else tr('invalid')); return
        except OSError:
            self.editor_error(503,tr('storageError')); return
        try:
            if not self.server.stats.reset():
                self.editor_error(409,tr('stopFirst')); return
        except OSError:
            self.send_error(503); return
        self.send_response(204); self.end_headers()

    def log_message(self, format, *args):
        pass  # No per-request console traffic in the camera loop.


class LanPageServer(ThreadingHTTPServer):
    def refresh_profiles(self):
        if self.revision != PROFILE_REV:
            self.profiles, self.avatars = dashboard_profiles(self.root)
            self.revision = PROFILE_REV

    def server_bind(self):
        # No reverse DNS lookup on startup (important on offline hotspots).
        TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address

    def get_request(self):
        client, address = super().get_request()
        client.settimeout(5)
        return client, address


@contextmanager
def lan_page(host='0.0.0.0', port=8080, stats=None, profile_root=None):
    try:
        path = Path(__file__).resolve().parent/'web/index.html'
        page = localized_page((path if path.is_file() else DATA/'dashboard/web/index.html').read_text(encoding='utf-8'))
        server = LanPageServer((host, port), LanPageHandler)
    except OSError as error:
        print(f'[pet_guard] LAN page unavailable on port {port}: {error}', flush=True)
        yield 'LAN: unavailable'
        return
    with server:
        server.page = page
        root = profile_root or Path(__file__).resolve().parent
        server.root,server.revision = root,-1
        server.refresh_profiles()
        server.stats = stats if stats is not None else new_statistics()
        address = host
        if host == '0.0.0.0':
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                    probe.connect(('192.0.2.1', 9))  # Select local route; no data sent.
                    address = probe.getsockname()[0]
            except OSError:
                address = '<board-IP>'
        url = f'http://{address}:{server.server_port}/'
        worker = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .1}, daemon=True)
        worker.start()
        try:
            print(f'[pet_guard] LAN page: {url}', flush=True)
            yield url
        finally:
            server.shutdown()
            worker.join()
LOG = logging.getLogger('pet_guard')
LOG.addHandler(logging.NullHandler())
LOG.propagate = False


def exit_signal(error):
    """Recover only signum from MaixPy's handler during SystemExit unwinding."""
    if isinstance(error, SystemExit):
        tb = error.__traceback__
        while tb:
            if tb.tb_frame.f_code.co_name == 'signal_handle':
                signum = tb.tb_frame.f_locals.get('signum')
                if isinstance(signum, int):
                    try:
                        return f' signal={signal.Signals(signum).name}({int(signum)})'
                    except ValueError:
                        return f' signal={int(signum)}'
            tb = tb.tb_next
    return ''


def start():
    """Keep diagnostics on the board even if the IDE console disappears."""
    print(f'[pet_guard] Starting v0.15.0 ({LANGUAGE}) from {__file__}', flush=True)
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
        LOG.info('Starting v0.15.0 health=%s', process_health())
        try:
            run()
        except BaseException as error:
            # Do not log exception text, request data or local variables.
            tb = error.__traceback__
            while tb and tb.tb_next:
                tb = tb.tb_next
            LOG.error('Exit %s at %s:%s%s', type(error).__name__, tb.tb_frame.f_code.co_name, tb.tb_lineno,
                      exit_signal(error))
            raise
        LOG.info('Normal exit; resources released')


def profile_path(root):
    managed = DATA/'profiles.json'
    if managed.is_file():
        return managed
    return root / 'config/pets.json'


def permission_overrides(path):
    try:
        values = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    if not isinstance(values, dict) or any(type(v) is not bool for v in values.values()):
        raise ValueError('Invalid saved permissions')
    return values


def effective_pets(profile, permissions):
    pets = json.loads(profile.read_text(encoding='utf-8'))['pets']
    values = {} if profile == DATA/'profiles.json' else permission_overrides(permissions)
    for pet in pets:
        if pet['name'] in values:
            pet['allowed'] = values[pet['name']]
    return pets


class ProfileError(ValueError):
    pass


def web_profiles(root):
    pets = effective_pets(profile_path(root),DATA/'permissions.json')
    rev = hashlib.sha256(json.dumps(pets,sort_keys=True).encode()).hexdigest()
    return pets, rev


def media_choices(root):
    def names(folder, extensions):
        files = set()
        for base in (root/folder,DATA/'media'/folder):
            if base.is_dir():
                files.update(p.name for p in base.iterdir() if p.suffix.lower() in extensions
                             and not p.is_symlink() and p.is_file())
        return sorted(files)
    return dict(images=names('pet_images',{'.jpg','.jpeg','.png'}), sounds=names('sounds',{'.wav'}))


def atomic_bytes(path, data):
    path.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
            temp = f.name; f.write(data); f.flush(); os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp and os.path.exists(temp): os.unlink(temp)


def save_managed_profiles(pets):
    global PROFILE_REV
    atomic_bytes(DATA/'profiles.json',(json.dumps({'pets':pets},ensure_ascii=False,indent=2)+'\n').encode())
    PROFILE_REV += 1


def store_media(data, kind):
    if kind == 'avatar' and data.startswith(b'\xff\xd8\xff'):
        folder,ext = 'pet_images','.jpg'
    elif kind == 'avatar' and data.startswith(b'\x89PNG\r\n\x1a\n'):
        folder,ext = 'pet_images','.png'
    elif kind == 'wav':
        with wave.open(io.BytesIO(data),'rb') as w:
            if (w.getframerate(),w.getnchannels(),w.getsampwidth()) != (24000,1,2) or not 0 < w.getnframes() <= 240000 or len(w.readframes(w.getnframes())) != 2*w.getnframes():
                raise ProfileError(tr('badWav'))
        folder,ext = 'sounds','.wav'
    else:
        raise ProfileError(tr('badFile'))
    name = 'upload-'+hashlib.sha256(data).hexdigest()[:20]+ext
    atomic_bytes(DATA/'media'/folder/name,data)
    return name


def validate_profiles(rows,root):
    if not isinstance(rows,list) or not 1 <= len(rows) <= 12:
        raise ProfileError(tr('badCount'))
    pets, used = [], set()
    for row in rows:
        if not isinstance(row,dict): raise ProfileError(tr('badProfile'))
        def text(key,limit):
            v = row.get(key)
            if not isinstance(v,str) or not v.strip() or len(v.strip())>limit:
                raise ProfileError(tr('badField',field=tr(key),limit=limit))
            return v.strip()
        name = text('name',48)
        if name.casefold() in used|{'unknown'} or any(c in name for c in '/\\') or not name.isprintable():
            raise ProfileError(tr('badName'))
        used.add(name.casefold())
        colors = row.get('colors')
        if not isinstance(colors,list) or not 1<=len(colors)<=12 or any(not isinstance(c,str) or not c.strip() or len(c)>40 for c in colors):
            raise ProfileError(tr('badColors'))
        if row.get('species') not in ('dog','cat') or row.get('size') not in ('small','medium','large') or type(row.get('allowed')) is not bool:
            raise ProfileError(tr('badChoice'))
        pet = dict(name=name,species=row['species'],size=row['size'],colors=[c.strip() for c in colors],
                   description=text('description',600),allowed=row['allowed'])
        for field,folder,exts,default in [('avatar','pet_images',{'.png','.jpg','.jpeg'},''),
                ('enter_wav','sounds',{'.wav'},'unauthorized_entry.wav'),('exit_wav','sounds',{'.wav'},'approved_exit.wav')]:
            filename=row.get(field) or default
            if not filename: continue
            if not isinstance(filename,str) or Path(filename).suffix.lower() not in exts or not media_file(root,folder,filename):
                raise ProfileError(tr('missingMedia',field=tr(field)))
            if folder=='sounds': wav_pcm(media_file(root,folder,filename))
            pet[field]=filename
        pets.append(pet)
    return pets


def cue_paths(root, pet):
    paths = []
    for field, default in [('enter_wav', 'unauthorized_entry.wav'), ('exit_wav', 'approved_exit.wav')]:
        filename = pet.get(field, default)
        if not isinstance(filename, str) or Path(filename).name != filename or not filename.endswith('.wav'):
            raise ValueError('Expected a WAV filename')
        path = media_file(root,'sounds',filename) or root/'sounds'/filename
        if not path.is_file() and filename != default:
            print(f'[pet_guard] {pet["name"]}: missing {filename}; using generic {default}', flush=True)
            path = root / 'sounds' / default
        paths.append(path)
    return paths


def identity_config():
    root = Path(__file__).resolve().parent
    config_root = root / 'config'
    pet_file = profile_path(root)
    pets = effective_pets(pet_file, DATA / 'permissions.json')
    print(f'[pet_guard] Pet profiles: {pet_file.resolve()}', flush=True)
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
            sounds[name] = cue_paths(root, pet)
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
                    min_request_interval_seconds=3.0, max_requests_per_minute=12,
                    single_pet_confidence=SINGLE_PET_CONFIDENCE)
    for field, default in defaults.items():
        value = policy.get(field, default)
        limit = {'warning_margin': (0,.2), 'retry_seconds': (.25,60),
                 'identity_refresh_seconds': (1,60), 'disappearance_seconds': (1,30),
                 'disappearance_frames': (2,120), 'min_request_interval_seconds': (.5,120),
                 'max_requests_per_minute': (1,120), 'single_pet_confidence': (.80,1)}.get(field, (1,10))
        if type(value) not in (int, float) or not limit[0] <= value <= limit[1]:
            raise ValueError('Invalid policy setting')
        if (field.endswith('_frames') or field == 'max_requests_per_minute') and type(value) is not int:
            raise ValueError('Expected integer frames')
        defaults[field] = value
    return (prompt, names), zone, sounds, volume, margin, defaults


def snapshot(frame):
    # Encode once, before drawing the zone, names or YOLO boxes.
    encoded = frame.to_jpeg(quality=90)
    if encoded is None:
        raise ValueError('Encoder returned no image')
    jpeg = bytes(encoded.to_bytes())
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
        results.append((name, status, center, pet['confidence']))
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
    phase = 'connect'
    # A scene older than 12s cannot authorize a cue. Don't knowingly upload
    # one after a slow DNS lookup, or spend another 15s awaiting its reply.
    deadline = start_time + 10
    def remaining():
        left = deadline - time.perf_counter()
        if left <= 0:
            raise TimeoutError()
        return left

    try:
        conn = http.client.HTTPSConnection("api.modelbest.cn", timeout=min(4, remaining()), context=tls_context())
        try:
            prepared = time.perf_counter()
            conn.connect()
            connected = time.perf_counter()
            conn.sock.settimeout(remaining())
            phase = 'send'
            conn.request("POST", "/v1/chat/completions", body, {
                "Authorization": "Bearer " + key, "Content-Type": "application/json"})
            uploaded = time.perf_counter()
            phase = 'response'
            conn.sock.settimeout(remaining())
            with conn.getresponse() as response:
                if response.status != 200:
                    status = f"HTTP {response.status}"
                    if response.status == 429:
                        delay = retry_after_seconds(response.getheader('Retry-After'))
                        if delay is not None:
                            status += f' retry_after={delay:.1f}'
                    print(f'[pet_guard] MAP: {status}', flush=True)
                else:
                    conn_timeout = remaining()
                    if conn.sock is not None:
                        conn.sock.settimeout(conn_timeout)
                    reply = json.loads(response.read(65536))
                    remaining()
                    result = parse_identity(reply['choices'][0]['message']['content'], names)
                    end = time.perf_counter()
                    timing(f'prepare={prepared-start_time:.3f}s connect={connected-prepared:.3f}s '
                           f'send={uploaded-connected:.3f}s wait_read_parse={end-uploaded:.3f}s '
                           f'worker={end-start_time:.3f}s')
                    return result
        finally:
            conn.close()
    except TimeoutError:
        status = f'Timeout ({phase})'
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
            tr('hardwareBusy',path=BUSY)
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


class DeviceTheme:
    """Small native drawing vocabulary shared by the editor, preview and cards."""
    def __init__(self, image):
        rgb = image.Color.from_rgb
        self.paper = rgb(245,245,238); self.card = rgb(255,254,250)
        self.forest = rgb(25,62,54); self.ink = rgb(23,60,52); self.sub = rgb(83,108,97)
        self.leaf = rgb(155,217,183); self.warm = rgb(243,186,145); self.line = rgb(217,223,212)
        self.muted = rgb(224,227,217); self.dim = rgb(92,99,90); self.green = rgb(38,105,76)

    def panel(self, c, x,y,w,h,color,r=8):
        c.draw_rect(x+r,y,w-2*r,h,color,-1)
        c.draw_rect(x,y+r,w,h-2*r,color,-1)
        for cx in (x+r,x+w-r-1):
            for cy in (y+r,y+h-r-1):
                c.draw_circle(cx,cy,r,color,-1)

    def text(self,c,x,y,value,color=None,wrap=False):
        c.draw_string(x,y,str(value),self.ink if color is None else color,font='pet',wrap=wrap)

    def button(self,c,x,y,w,h,label,style):
        bg,fg = {'primary':(self.green,self.card),'secondary':(self.leaf,self.forest),
                 'disabled':(self.muted,self.dim),'working':(self.warm,self.ink),
                 'stop':(self.forest,self.leaf)}[style]
        self.panel(c,x,y,w,h,bg)
        width = sum(12 if ord(ch)<128 else 22 for ch in label)
        self.text(c,x+max(6,(w-width)//2),y+(h-24)//2,label,fg)


def device_controls(ready, drawing, can_confirm, armed, busy, available):
    if drawing:
        return [(tr('redraw'),'working','redraw'),
                (tr('confirm'),'primary','confirm') if can_confirm else ('','hidden',None),
                (tr('cancel'),'secondary','cancel')]
    edit = (tr('stopDraw') if armed else tr('busy'),'disabled',None) if armed or busy else (
        tr('resetZone') if ready else tr('draw'),'secondary','draw')
    if armed:
        guard = (tr('stop'),'stop','toggle')
    elif ready and available and not busy:
        guard = (tr('start'),'primary','toggle')
    else:
        guard = (tr('drawFirst') if not ready else (tr('checkConfig') if not available else tr('wait')),'disabled',None)
    return [edit,guard]


class PetSettings:
    """One paged, opaque pet card; edits only the active profile's allowed boolean."""
    def __init__(self, root):
        self.root = root
        self.path = profile_path(root)
        self.permissions = DATA / 'permissions.json'
        self.pets = effective_pets(self.path, self.permissions)
        if not self.pets or any(not isinstance(p, dict) or not isinstance(p.get('name'), str)
                                or type(p.get('allowed')) is not bool for p in self.pets):
            raise ValueError('Invalid profiles')
        self.index = 0
        self.menu = False
        self.notice = ''
        self.dirty = True

    @property
    def pet(self):
        return self.pets[self.index]

    def set_allowed(self, value, sounds):
        with PROFILE_LOCK:
            return self._set_allowed(value, sounds)

    def _set_allowed(self, value, sounds):
        if self.path != profile_path(self.root):
            raise ValueError('Profile changed; reopen settings')
        data = json.loads(self.path.read_text(encoding='utf-8'))
        name = self.pet['name']
        matches = [p for p in data['pets'] if p['name'] == name]
        if len(matches) != 1:
            raise ValueError('Profile changed')
        paths = None if value else cue_paths(self.root, matches[0])
        if paths:
            for path in paths:
                wav_pcm(path)
        if self.path == DATA/'profiles.json':
            matches[0]['allowed'] = value
            save_managed_profiles(data['pets'])
            self.pet['allowed'] = value
            if paths is None: sounds.pop(name,None)
            else: sounds[name]=paths
            return
        values = permission_overrides(self.permissions)
        values[name] = value
        self.permissions.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile('w', dir=self.permissions.parent, encoding='utf-8', delete=False) as out:
                temp = out.name
                json.dump(values, out, ensure_ascii=False, indent=2)
                out.write('\n'); out.flush(); os.fsync(out.fileno())
            os.replace(temp, self.permissions)
            directory = os.open(self.permissions.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temp and os.path.exists(temp):
                os.unlink(temp)
        if permission_overrides(self.permissions).get(name) is not value:
            raise ValueError('Permission read-back mismatch')
        self.pet['allowed'] = value
        if value:
            sounds.pop(name, None)
        else:
            sounds[name] = paths
        print(f'[pet_guard] Permission verified: {name} allowed={value} path={self.permissions.resolve()}', flush=True)

    def tap(self, x, y, sounds):
        self.dirty = True
        if x >= 520 and y < 56:
            return 'back'
        if self.menu:
            self.menu = False
            if 390 <= x < 620 and 285 <= y < 381:
                try:
                    self.set_allowed(y < 333, sounds)
                    self.notice = tr('saved')
                except (OSError, ValueError, TypeError, KeyError, wave.Error, EOFError) as error:
                    print(f'[pet_guard] Permission not verified: {self.permissions.resolve()} ({type(error).__name__})', flush=True)
                    self.notice = tr('notSaved')
            return
        if 390 <= x < 620 and 234 <= y < 283:
            self.menu = True
        elif y >= 422:
            if x < 170 and self.index > 0:
                self.index -= 1
                self.notice = ''
            elif x >= 470 and self.index+1 < len(self.pets):
                self.index += 1
                self.notice = ''

    def avatar(self, canvas, image, fmt):
        name = self.pet['name']
        folder = (self.root / 'pet_images').resolve()
        filenames = [self.pet['avatar']] if self.pet.get('avatar') else [name+ext for ext in ('.jpg','.png','.jpeg')]
        for filename in filenames:
            if not isinstance(filename, str) or Path(filename).name != filename:
                continue
            path = media_file(self.root,'pet_images',filename)
            if path is None:
                continue
            try:
                thumb = image.load(str(path)).resize(144,144,image.Fit.FIT_COVER).to_format(fmt)
                canvas.draw_image(24,72,thumb)
                # Mask the square's corners with the card colour. Use pixel
                # centres and integer spans; never modify the source photo.
                background = image.Color.from_rgb(255,254,250)
                for row in range(144):
                    span = isqrt(144**2 - (2*row + 1 - 144)**2)
                    inset = (144-span)//2
                    if inset:
                        canvas.draw_rect(24,72+row,inset,1,background,-1)
                        canvas.draw_rect(168-inset,72+row,inset,1,background,-1)
                return
            except (OSError, RuntimeError, AttributeError, ValueError):
                continue
        # Draw a default paw avatar locally; no bundled or network image needed.
        mint = image.Color.from_rgb(54,100,78)
        canvas.draw_circle(96,144,71,image.Color.from_rgb(220,233,217),-1)
        for x,y,r in [(96,159,29),(56,131,10),(80,112,11),(109,112,11),(133,131,10)]:
            canvas.draw_circle(x,y,r,mint,-1)

    def render(self, image, fmt, saving=False):
        t = DeviceTheme(image)
        c = image.Image(WIDTH,HEIGHT,fmt,bg=t.paper)
        t.button(c,520,4,112,48,tr('back'),'secondary')
        t.panel(c,12,60,616,168,t.card,12)
        self.avatar(c,image,fmt)
        p = self.pet
        t.text(c,190,75,p['name']); t.text(c,190,116,tr('profileLine',species=STRINGS.get(p.get('species'),''),size=STRINGS.get(p.get('size'),'')),t.sub)
        t.text(c,190,158,tr('colorLine',colors=', '.join(map(str,p.get('colors',[])))),t.sub,True)
        t.panel(c,12,232,616,55,t.card,12); t.text(c,24,247,tr('permission'))
        permission = tr('allow') if p['allowed'] else tr('deny')
        t.button(c,390,234,230,49,tr('saving') if saving else permission,
                 'working' if self.menu or saving else 'secondary')
        t.panel(c,12,302,616,78,t.card,12)
        t.text(c,24,312,tr('descLine',description=p.get('description','')),t.sub,True)
        c.draw_rect(0,383,WIDTH,97,t.paper,-1); t.text(c,24,390,self.notice,t.sub)
        t.button(c,8,422,160,52,tr('previous'),'disabled' if self.index == 0 else 'secondary')
        t.button(c,472,422,160,52,tr('next'),'disabled' if self.index+1 == len(self.pets) else 'secondary')
        t.text(c,286,438,f'{self.index+1} / {len(self.pets)}',t.sub)
        if self.menu and not saving:
            for i,value in enumerate((True,False)):
                chosen = p['allowed'] is value
                t.button(c,390,285+48*i,230,48,tr('allow') if value else tr('deny'),
                         'primary' if chosen else 'secondary')
        return c


def overlay(image, fmt, message, playing, detector_status, armed, api_status=None,
            editor_state=(False, False, None), available=True, working=False, dragging=False):
    """Create the transparent status layer shown above the camera preview."""
    canvas = image.Image(
        WIDTH,
        HEIGHT,
        fmt,
        bg=image.Color.from_rgba(0, 0, 0, 0),
    )
    t = DeviceTheme(image)
    canvas.draw_rect(0, 0, WIDTH, HEADER_HEIGHT, t.forest, -1)
    ready, drawing, rect = editor_state
    title = (tr('preview') if dragging else tr('drag')) if drawing else (tr('guardOn') if armed else tr('idle'))
    t.text(canvas,12,8,title,t.card)
    badge = (tr('saveFailed') if drawing and message == 'save_error' else tr('audioError') if message == 'wav_error' else
             tr('playing') if playing else api_status or tr('apiReady'))
    attention = working or playing or message in ('save_error','wav_error') or badge not in (tr('apiReady'),tr('apiIdle'))
    t.text(canvas,310,8,badge,t.warm if attention else t.leaf)
    t.button(canvas,532,2,104,36,tr('settings'),'disabled' if dragging else 'secondary')
    controls = device_controls(ready,drawing,bool(rect) and not dragging,armed,working or playing,available)
    width = WIDTH//len(controls)
    for i,(label,style,_) in enumerate(controls):
        if style != 'hidden':
            t.button(canvas,4+i*width,BUTTON_TOP,width-8,48,label,style)
    if drawing:
        cyan = t.leaf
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
            self.error = tr('modelMissing',path=self.model_path)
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
            self.error = tr('modelFailed',error=type(error).__name__)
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
        return filter_pet_boxes(results)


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


def filter_pet_boxes(boxes):
    """Drop only weak near-identical hypotheses for an already strong box.

    The lower YOLO cutoff helps ByteTrack during misses but a competing class
    on almost identical pixels isn't independent crossing evidence. Keep all
    strong competitors and weaker boxes with genuinely different extents.
    """
    kept = []
    for box in sorted(boxes, key=lambda b: b['score'], reverse=True):
        if box['score'] < MIN_SCORE and any(b['score'] >= MIN_SCORE and overlap(b, box) >= .85 for b in kept):
            continue
        kept.append(box)
        if len(kept) == MAX_DETECTIONS:
            break
    return kept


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


def match_scene(results, boxes, width, height):
    # Compare with ALL original boxes, even those outside the zone. Never
    # assign by response order, or guess when two pets share one box.
    matches = {}
    for name, _, center, *_ in results:
        if center is None:
            continue
        x, y = center[0] * width / 1000, center[1] * height / 1000
        hits = [i for i, b in enumerate(boxes) if b['x'] <= x < b['x'] + b['w']
                and b['y'] <= y < b['y'] + b['h']]
        for i in hits:
            matches[i] = name if len(hits) == 1 and i not in matches else 'unknown'
    return matches


def strong_single_match(results, boxes, profiles, width, height, threshold=SINGLE_PET_CONFIDENCE):
    if len(results) != 1 or len(boxes) != 1:
        return False
    name, _, center, score = results[0]
    b = boxes[0]
    if (name == 'unknown' or profiles.get(name) != b['label'] or center is None
            or score < threshold or b['score'] < MIN_SCORE):
        return False
    x, y = center[0]*width/1000, center[1]*height/1000
    return (b['x']+.1*b['w'] <= x <= b['x']+.9*b['w'] and
            b['y']+.1*b['h'] <= y <= b['y']+.9*b['h'])


def draw_detections(frame, tracks, image, zone):
    """Draw local YOLO results directly on the camera frame."""
    if zone:
        l, t, r, b = zone
        frame.draw_rect(l, t, r-l, b-t, image.Color.from_rgb(255, 208, 30), 2)
    for pet in tracks:
        item = pet.box
        x, y, w, h = item["x"], item["y"], item["w"], item["h"]
        color = image.Color.from_rgb(155, 217, 183) if item['label'] == 'cat' else image.Color.from_rgb(243, 186, 145)
        frame.draw_rect(x, y, w, h, color, 3)
        # Boxes at the edge may be narrower than the center marker.
        mw, mh = min(6,w), min(5,h)
        frame.draw_rect(x+(w-mw)//2, y+h-mh, mw, mh, color, -1)
        state = tr('zone' if pet.present else 'outside')
        label = pet.name if pet.name != 'unknown' or pet.candidate == 'unknown' else f'{pet.candidate}?'
        if label == 'unknown': label = tr('unknown')
        text = f'#{pet.number} {label} {state} {item["score"]:.2f}'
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
        stats = new_statistics()
        resources.enter_context(lan_page(stats=stats))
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
        # Capture before reading; a concurrent web save will force a reload.
        loaded_revision = PROFILE_REV
        try:
            config, bounds, sounds, volume, margin, policy = identity_config()
            message = tr('vlmReady' if key else 'keyMissing')
        except Exception:
            message = tr('checkConfig')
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
        settings_page = None
        stop = threading.Event()
        speaker = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        network = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        previous = None
        detector_status = (
            tr('modelLoaded')
            if detector.model is not None
            else tr('modelUnavailable',error=detector.error)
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
                if not armed and loaded_revision != PROFILE_REV:
                    with PROFILE_LOCK:
                        try:
                            config, _, sounds, _, _, _ = identity_config()
                            guard.sounds = sounds
                            guard.reset_session()
                            if settings_page is not None:
                                settings_page = PetSettings(Path(__file__).resolve().parent)
                                settings_page.notice = tr('profilesUpdated')
                        except (OSError,ValueError,KeyError,TypeError):
                            config = None
                            message = tr('checkConfig')
                        loaded_revision = PROFILE_REV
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
                    if success and guard.audio_inflight:
                        _, name, kind = guard.audio_inflight
                        stats.cue(name, kind)
                    guard.audio_finished(success, now)
                    if not success:
                        message = 'wav_error'
                        print('[pet_guard]', message, flush=True)
                    playback = None
                stage = 'touch'
                touch_state = hardware.call('touch', touch.read)
                x, y, down = touch_state if touch_state is not None else (0, 0, pressed)
                touch_start = down and not pressed and 0 <= x < WIDTH and 0 <= y < HEIGHT
                tapped = touch_start and y >= BUTTON_TOP
                pressed = down
                if settings_page is not None:
                    if touch_start and settings_page.menu and 390 <= x < 620 and 285 <= y < 381:
                        hardware.call('settings display', lambda: layer.show(settings_page.render(image,layer.format(),saving=True)))
                    if touch_start and settings_page.tap(x,y,sounds) == 'back':
                        settings_page = None
                        previous, next_overlay = None, 0
                        last_frame = now
                    else:
                        if settings_page.dirty:
                            def show_settings():
                                layer.show(settings_page.render(image, layer.format()))
                                return True
                            settings_page.dirty = not hardware.call('settings display', show_settings)
                        time.sleep(.02)
                        continue
                elif touch_start and x >= 532 and y < HEADER_HEIGHT and not editor.anchor:
                    stats.stop('settings opened')
                    armed = False
                    stop.set()
                    stop = threading.Event()
                    guard.reset_session()
                    editor.cancel()
                    try:
                        settings_page = PetSettings(Path(__file__).resolve().parent)
                        settings_page.notice = tr('autoSave')
                    except (OSError, ValueError, KeyError, TypeError):
                        print('[pet_guard] Cannot open pet settings; check config directory', flush=True)
                    previous, next_overlay = None, 0
                    continue
                action = None
                if tapped:
                    controls = device_controls(editor.ready, editor.drawing, bool(editor.rect) and not editor.anchor,
                                               armed, request is not None or playback is not None,
                                               bool(config and key and detector.model is not None))
                    action = controls[min(len(controls)-1,x//(WIDTH//len(controls)))][2]
                if editor.drawing:
                    editor.touch(x,y,down)
                    if tapped:
                        if action == 'redraw':
                            editor.begin()
                        elif action == 'cancel':
                            editor.cancel()
                            message = tr('cancelled')
                        elif action == 'confirm':
                            try:
                                bounds = editor.save()
                                zone, guard.approach = zone_geometry(bounds, camera_width, camera_height, margin, policy)
                                guard.reset_session()
                                message = tr('zoneSaved')
                            except (OSError, ValueError):
                                message = 'save_error'
                        next_overlay = 0
                    tapped = False
                if tapped:
                    if action == 'draw':
                        editor.begin()
                        message = tr('drawTip')
                    elif action == 'toggle':
                        if not armed:
                            if not editor.ready:
                                message = tr('confirmFirst')
                                next_overlay = 0
                                continue
                            if playback:
                                message = tr('wait')
                                continue
                            try:
                                for pair in sounds.values():
                                    for path in pair:
                                        wav_pcm(path)
                            except Exception as error:
                                message = 'wav_error'
                                print('[pet_guard]', message, error, flush=True)
                                hardware.call('overlay', show_ui, (message, False, detector_status, armed,
                                              tr('audioError'), (editor.ready, False, None), True, False, False))
                                continue
                        with PROFILE_LOCK:
                            if not armed and loaded_revision != PROFILE_REV:
                                continue  # A web save raced this tap. Reload before arming.
                            armed = not armed
                            if armed:
                                stats.start()
                            else:
                                stats.stop('disarmed')
                        stop.set()
                        stop = threading.Event()
                        guard.reset_session()
                        message = tr('guardOn' if armed else 'guardOff')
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
                        detector_status = detector.error or tr('counts',boxes=len(detections),tracks=len(visible),inside=sum(p.inside for p in visible))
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
                            LOG.info('Scene finished status=%s count=%d elapsed=%.1fs', status or 'OK', len(results), now-sent)
                            guard.api_outcome(status, now)
                            if generation != guard.generation:
                                LOG.info('Obsolete session response ignored')
                                results, status = [], tr('oldSession')
                            # A fresh cloud sighting contradicts disappearance even
                            # when it cannot be assigned to a current YOLO track.
                            guard.observe_scene(results, sent, now)
                            timing(f'capture_to_result={now-sent:.3f}s')
                            matches = match_scene(results, original_boxes, camera_width, camera_height)
                            for target, visit, index in targets:
                                if generation != guard.generation or status not in ('', 'No pets'):
                                    continue
                                if index not in matches:
                                    print(f'[pet_guard] #{target.number} no associated VLM observation', flush=True)
                                    continue
                                name = matches[index]
                                strong = (len(visible) == 1 and visible[0] is target and
                                          len(detections) == 1 and target.box['label'] == config[1].get(name) and
                                          strong_single_match(results, original_boxes, config[1], camera_width, camera_height,
                                                              policy.get('single_pet_confidence', SINGLE_PET_CONFIDENCE)))
                                if guard.accept(target, visit, sent, now, name, automatic, strong_single=strong):
                                    if automatic and name == 'unknown':
                                        target.retry = now + guard.retry_seconds
                                    visibility = '' if target in visible else ' (retained track; audio waits for visibility)'
                                    phase = 'confirmed' if target.name != 'unknown' else ('candidate 1/2' if name != 'unknown' else 'uncertain')
                                    print(f'[pet_guard] #{target.number} {phase}: {name}{visibility}', flush=True)
                                else:
                                    reason = guard.rejection(target, visit, sent, now, name, automatic)
                                    print(f'[pet_guard] #{target.number} snapshot only: {reason or "not visible"}', flush=True)
                            for _, detail, center, *_ in results:
                                print('[pet_guard] Scene:', detail, center, flush=True)
                            summary = ' | '.join(row[0] for row in results)
                            if len(results) == 1:
                                summary = results[0][1]
                            message = status if status and status != 'No pets' else tr('snapshot',result=summary or status)
                            next_overlay = 0
                        # Queue a ready cue before encoding another animal's frame.
                        if armed:
                            stats.observe(guard.tracks, visible, now)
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
                                message = tr('identifying')
                                LOG.info('Full frame submitted boxes=%d', len(detections))
                                print('[pet_guard]', message, flush=True)
                            except Exception as error:
                                LOG.error('Frame submission failed: %s', type(error).__name__)
                                print(f'[pet_guard] Frame submission failed at {stage}: {type(error).__name__}; no request submitted', flush=True)
                                message = tr('captureFailed')
                            next_overlay = 0
                        if not editor.drawing:
                            stage = 'drawing'
                            draw_detections(frame, visible, image, zone if editor.ready else None)
                    except Exception as error:
                        guard.absence.clear()
                        guard.zone_clear_since = None
                        guard.zone_clear_frames = 0
                        detector_status = tr('frameError',error=type(error).__name__)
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
                    guard.camera_poll(now)
                    if not stalled and now - last_frame > 2:
                        stalled = True
                        LOG.warning('No camera frames for 2s')
                        detector_status = tr('noFrames')
                    time.sleep(0.005)
                if now >= next_overlay:
                    label = tr('apiReady') if armed else tr('apiIdle')
                    if request:
                        label = tr('apiWorking', s=int(now-submitted))
                    elif armed and now < guard.scene_retry:
                        label = tr('apiRetry', s=int(guard.scene_retry-now)+1)
                    elif armed and now < guard.request_deadline(now) and guard.due_tracks(guard.last_visible, now):
                        label = tr('apiCooldown', s=int(guard.request_deadline(now)-now)+1)
                    # Cache only visible overlay inputs, not changing detection counts or
                    # VLM details which are logged/drawn separately on the preview.
                    ui_message = message if message in ('save_error','wav_error') else ''
                    state = (ui_message, playback is not None, '', armed, label,
                             (editor.ready, editor.drawing, editor.rect), bool(config and key and detector.model is not None),
                             request is not None, bool(editor.anchor))
                    if state != previous:
                        if hardware.call('overlay', show_ui, state):
                            previous = state
                    next_overlay = now + 0.2
            LOG.info('MaixPy requested exit (app.need_exit)')
        except (KeyboardInterrupt, SystemExit):
            stats.stop('app interrupted')
            raise
        except BaseException:
            stats.stop('app failure')
            raise
        finally:
            stats.stop('app exiting')
            stop.set()
            guard.reset_session()
            LOG.info('Loop ending stage=%s health=%s', stage, process_health())
            print(
                f"[pet_guard] stopped after {time.monotonic() - started:.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    start()