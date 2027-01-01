"""LAN dashboard, profile editing and statistics HTTP routes."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
from pathlib import Path
from socketserver import TCPServer
import hashlib
import json
import socket
import threading
import wave

from . import config, paths, profiles
from .setup_key import save_key
from .diagnostics import LOG
from .i18n import localized_page, tr
from .profiles import PROFILE_LOCK, ProfileError, media_choices, media_file, profile_path, save_managed_profiles, store_media, validate_profiles, web_profiles
from .statistics import Statistics
from .traits import species_id


def dashboard_profiles(root):
    """Allowlist only configured pet images. Never accept filenames from HTTP."""
    profiles, avatars = {}, {}
    try:
        pets = json.loads(profile_path(root).read_text(encoding='utf-8'))['pets']
        for p in pets:
            name = p['name']
            if not isinstance(name, str) or not name.strip() or name.casefold() == 'unknown':
                continue
            profile = profiles[name] = {'species':species_id(p.get('species','')), 'avatar':None}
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
    def local_key_access(self):
        # A forwarded browser uses the camera's loopback socket. Host alone
        # is untrusted; check both ends and reject DNS-rebinding hostnames.
        host, _, port = self.headers.get('Host','').partition(':')
        return (self.client_address[0] == '127.0.0.1' and
                self.connection.getsockname()[0] == '127.0.0.1' and
                host in ('127.0.0.1', 'localhost') and (not port or port.isdecimal()))

    def end_headers(self):
        if self.path.split('?',1)[0] in ('/config', '/api/key'):
            self.send_header('X-Frame-Options', 'DENY')
            self.send_header('Content-Security-Policy', "frame-ancestors 'none'; form-action 'none'; connect-src 'self'; base-uri 'none'")
        super().end_headers()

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
        elif route == '/api/key':
            with PROFILE_LOCK, self.server.stats.lock:
                key, managed = config.key_info()
                body = json.dumps(dict(configured=bool(key), managed=managed, local=self.local_key_access(),
                                       armed=self.server.stats.active is not None, revision=config.KEY_REV)).encode()
            mime = 'application/json; charset=utf-8'
        elif route in ('/settings', '/config'):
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
        if self.path not in ('/api/reset','/api/pets','/api/media','/api/key'):
            self.send_error(404); return
        if self.path == '/api/key' and not self.local_key_access():
            self.editor_error(403,tr('keyLocalOnly')); return
        # No PIN. Require browser same-origin JSON, not a cross-site form.
        upload = self.path == '/api/media'
        if (self.headers.get('Origin') != 'http://' + self.headers.get('Host','')
                or self.headers.get_content_type() != ('application/octet-stream' if upload else 'application/json')):
            self.send_error(403); return
        try:
            size = int(self.headers.get('Content-Length','0'))
            if not 0 < size <= (2*1024*1024 if upload else 65536 if self.path == '/api/pets' else 8192 if self.path == '/api/key' else 128):
                raise ValueError()
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError()
            if self.path != '/api/reset':
                with PROFILE_LOCK, self.server.stats.lock:
                    if self.server.stats.active is not None:
                        self.editor_error(409,tr('stopEdit')); return
                    if self.path == '/api/key':
                        payload = json.loads(raw)
                        if not isinstance(payload, dict) or type(payload.get('revision')) is not int:
                            raise ValueError()
                        if config.key_info()[1]:
                            self.editor_error(403,tr('keyManaged')); return
                        if config.KEY_REV != payload['revision']:
                            self.editor_error(409,tr('keyConflict')); return
                        try:
                            save_key(payload.get('key'))
                        except ValueError:
                            self.editor_error(400,tr('keyInvalid')); return
                        config.KEY_REV += 1
                        reply = dict(configured=True, revision=config.KEY_REV)
                    elif upload:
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
        if self.revision != profiles.PROFILE_REV:
            self.profiles, self.avatars = dashboard_profiles(self.root)
            self.revision = profiles.PROFILE_REV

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
        path = paths.ROOT/'web/index.html'
        page = localized_page((path if path.is_file() else paths.DATA/'dashboard/web/index.html').read_text(encoding='utf-8'))
        server = LanPageServer((host, port), LanPageHandler)
    except OSError as error:
        print(f'[pet_guard] LAN page unavailable on port {port}: {error}', flush=True)
        yield 'LAN: unavailable'
        return
    with server:
        server.page = page
        root = profile_root or paths.ROOT
        server.root,server.revision = root,-1
        server.refresh_profiles()
        server.stats = stats if stats is not None else Statistics(paths.DATA / 'statistics/events.jsonl')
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
