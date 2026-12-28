"""Application startup, hardware lifecycle and event loop."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from logging.handlers import RotatingFileHandler
import faulthandler
import logging
import threading
import time

from . import paths, profiles
from .audio import play_audio, wav_pcm
from .config import identity_config, load_key
from .diagnostics import LOG, error_location, exit_signal, process_health, timing
from .guard import Guard
from .hardware import HardwareIO, _busy_marker, open_touch
from .i18n import LANGUAGE, tr
from .paths import BUTTON_TOP, HEADER_HEIGHT, HEIGHT, MODEL, SINGLE_PET_CONFIDENCE, WIDTH
from .profiles import PROFILE_LOCK
from .server import lan_page
from .statistics import Statistics
from .tracking import LocalDetector
from .ui import PetSettings, device_controls, draw_detections, overlay
from .vision import identify, snapshot
from .observations import Observation
from .zones import ZoneEditor, zone_geometry


def start():
    """Keep diagnostics on the board even if the IDE console disappears."""
    print(f'[pet_guard] Starting v0.16.0 ({LANGUAGE}) from {__file__}', flush=True)
    with ExitStack() as cleanup:
        try:
            paths.DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
            handler = RotatingFileHandler(paths.DATA / 'guard.log', maxBytes=128*1024, backupCount=1)
            handler.setFormatter(logging.Formatter('%(asctime)s pid=%(process)d %(message)s'))
            LOG.setLevel(logging.INFO)
            LOG.addHandler(handler)
            cleanup.callback(handler.close)
            cleanup.callback(LOG.removeHandler, handler)
            if not faulthandler.is_enabled():
                faults = paths.DATA / 'fault.log'
                if faults.exists() and faults.stat().st_size > 128*1024:
                    faults.replace(paths.DATA / 'fault.log.1')
                stream = cleanup.enter_context(faults.open('a'))
                faulthandler.enable(stream)
                cleanup.callback(faulthandler.disable)
        except (OSError, RuntimeError):
            print('[pet_guard] Board diagnostics partially unavailable', flush=True)
        LOG.info('Starting v0.16.0 health=%s', process_health())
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


def run():
    from maix import app, audio, camera, display, image, touchscreen

    with _busy_marker(), ExitStack() as resources:
        stats = Statistics(paths.DATA / 'statistics/events.jsonl')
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
        loaded_revision = profiles.PROFILE_REV
        try:
            config, bounds, sounds, volume, margin, policy = identity_config()
            message = tr('vlmReady' if key else 'keyMissing')
        except Exception:
            message = tr('checkConfig')
            bounds, sounds, volume, margin = None, {}, 35, 0
            policy = dict(warning_margin=0, entry_frames=3, exit_frames=3,
                          retry_seconds=.5, identity_refresh_seconds=5)
        print(f"[pet_guard] {message}", flush=True)
        editor = ZoneEditor(paths.ROOT / 'config/policy.json')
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
                if not armed and loaded_revision != profiles.PROFILE_REV:
                    with PROFILE_LOCK:
                        try:
                            config, _, sounds, _, _, _ = identity_config()
                            guard.sounds = sounds
                            guard.reset_session()
                            if settings_page is not None:
                                settings_page = PetSettings(paths.ROOT)
                                settings_page.notice = tr('profilesUpdated')
                        except (OSError,ValueError,KeyError,TypeError):
                            config = None
                            message = tr('checkConfig')
                        loaded_revision = profiles.PROFILE_REV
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
                        settings_page = PetSettings(paths.ROOT)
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
                            if not armed and loaded_revision != profiles.PROFILE_REV:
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
                        if request and request.future.done():
                            completed, request = request, None
                            completed.apply(guard, now, visible, detections, config,
                                            camera_width, camera_height,
                                            policy.get('single_pet_confidence', SINGLE_PET_CONFIDENCE))
                            del completed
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
                            for pet in candidates:
                                pet.attempts += 1
                            try:
                                encode_start = time.perf_counter()
                                stage = 'JPEG'
                                jpeg = snapshot(frame)
                                timing(f'yolo_track={local_ms:.1f}ms jpeg={(time.perf_counter()-encode_start)*1000:.1f}ms '
                                       f'bytes={len(jpeg)} inside={[p.number for p in candidates if p.inside]} '
                                       f'approach={[p.number for p in candidates if not p.inside]}')
                                request = Observation.submit(network, identify, jpeg, key, config,
                                                             guard, now, detections, visible)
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
                        label = tr('apiWorking', s=int(now-request.sent))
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
