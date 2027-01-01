"""Full-frame MAP requests and identity-to-box matching."""
from email.utils import parsedate_to_datetime
from functools import lru_cache
from math import isfinite
import base64
import http.client
import json
import socket
import ssl
import time

from .diagnostics import LOG, timing
from .network import MAP_RESOLVER
from .paths import MIN_IDENTITY_CONFIDENCE, MIN_SCORE, SINGLE_PET_CONFIDENCE, VLM
from .traits import species_id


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
    species, name, score = species_id(data['species']), data['name'], data['confidence']
    if species not in ("cat", "dog", "unknown") or (name != "unknown" and names.get(name) != species):
        raise ValueError("Invalid identity")
    if type(score) not in (int, float) or not 0 <= score <= 1:
        raise ValueError("Invalid score")
    # Preserve the validated model choice for diagnostics only. Matching and
    # guard decisions still receive the filtered name, never the detail string.
    detail = f'species={species} model_name={name!r} confidence={score:.2%}'
    if name == 'unknown':
        return name, detail + ' model abstained'
    if score < MIN_IDENTITY_CONFIDENCE:
        return 'unknown', detail + f' filtered to unknown (<{MIN_IDENTITY_CONFIDENCE:.0%})'
    return name, detail + ' passed confidence filter'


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
            # CPython's per-connection socket factory, not a global DNS override.
            if hasattr(conn, '_create_connection'):
                conn._create_connection = MAP_RESOLVER.connect
            try:
                conn.connect()
            except OSError:
                MAP_RESOLVER.cached = None
                raise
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
    except (OSError, http.client.HTTPException) as error:
        # Only pre-upload network failures qualify for quicker recovery.
        if isinstance(error, socket.gaierror):
            status = 'DNS error'
        elif isinstance(error, TimeoutError):
            status = f'Timeout ({phase})'
        elif isinstance(error, ssl.SSLError):
            status = 'TLS error'
        elif phase == 'connect':
            status = 'Connection error'
        else:
            status = 'Network error'
        code = getattr(error, 'errno', None)
        LOG.warning('MAP failure phase=%s type=%s errno=%s elapsed=%.3fs',
                    'dns' if isinstance(error, socket.gaierror) else phase,
                    type(error).__name__, code if isinstance(code, int) else '-',
                    time.perf_counter() - start_time)
    except Exception:
        status = "Invalid response"
    return [], status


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
