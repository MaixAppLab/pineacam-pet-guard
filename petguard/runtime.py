"""Application startup, hardware lifecycle and event loop."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from logging.handlers import RotatingFileHandler
import faulthandler
import logging
import threading
import time

from . import config as settings, paths, profiles
from .audio import play_audio, wav_pcm
from .config import InvalidProfiles, display_mode, identity_config, load_key
from .diagnostics import LOG, boot_info, clock_offset, error_location, exit_signal, process_health, timing
from .guard import Guard
from .hardware import HardwareIO, _busy_marker, open_touch
from .i18n import LANGUAGE, tr
from .paths import BUTTON_TOP, HEADER_HEIGHT, HEIGHT, MODEL, SINGLE_PET_CONFIDENCE, WIDTH
from .profiles import PROFILE_LOCK
from .server import lan_page
from .statistics import Statistics
from .tracking import LocalDetector
from .ui import (CONFIRM_EXIT_BUTTON, EXIT_BUTTON, STAY_BUTTON, PetSettings,
                 device_controls, draw_detections, exit_page, hit_button, overlay, paint_controls)
from .vision import identify, snapshot
from .observations import Observation
from .zones import ZoneEditor, zone_geometry


def guard_blocker(model, key, config, config_error):
    if model is None:
        return 'guardModelMissing'
    if not key:
        return 'guardKeyMissing'
    if not config:
        return config_error
    return ''


def retry_label(status, seconds):
    key = {'DNS error': 'retryDNS', 'Connection error': 'retryNetwork',
           'Network error': 'retryNetwork', 'TLS error': 'retryTLS',
           'HTTP 401': 'retryAuth', 'HTTP 403': 'retryAuth'}.get(status, 'apiRetry')
    if status.startswith('Timeout'):
        key = 'retryTimeout'
    elif status.startswith('HTTP 429'):
        key = 'retryLimit'
    return tr(key, s=seconds)


def start():
    """Keep diagnostics on the board even if the IDE console disappears."""
    print(f'[pet_guard] Starting v0.16.2 ({LANGUAGE}) from {__file__}', flush=True)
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
        LOG.info('Starting v0.16.2 board=%s health=%s', boot_info(), process_health())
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


def finalize_session(stats, guard, stop, playback, reason):
    """Count only completed audio, then durably close the current session."""
    stop.set()
    if playback is not None:
        try:
            completed = playback.result() is True
        except Exception:
            completed = False
        if completed and guard.audio_inflight:
            _, name, kind = guard.audio_inflight
            stats.cue(name, kind)
        guard.audio_finished(completed, time.monotonic())
    stats.stop(reason)
    if stats.error:
        LOG.error('Session close could not be persisted; check device storage')


def run():
    from maix import app, audio, camera, display, err, image, touchscreen

    with ExitStack() as resources:
        # ExitStack unwinds in reverse order. Mark each step before it can block.
        def trace_close(name):
            resources.callback(LOG.info, 'Shutdown: closing %s', name)

        # MAP uses a JPEG copy, never live hardware. Join it last so a slow
        # connection cannot hold the camera reservation during an interrupt.
        network = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        trace_close('network worker')
        resources.enter_context(_busy_marker())
        trace_close('hardware reservation')
        stats = Statistics(paths.DATA / 'statistics/events.jsonl')
        resources.enter_context(lan_page(stats=stats))
        trace_close('LAN server')
        started = time.monotonic()
        offset = clock_offset()
        image.load_font("pet", "/maixapp/share/font/sans.ttf", 22)

        screen = display.Display()
        resources.callback(screen.close)
        trace_close('display')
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
        trace_close('camera')

        touch = open_touch(touchscreen)
        resources.callback(touch.close)
        trace_close('touchscreen')

        mode = display_mode(paths.ROOT)
        composite = mode == 'dev'
        print(f'[pet_guard] Display: {mode}', flush=True)
        layer = screen if composite else screen.add_channel()
        if not composite:
            resources.callback(layer.close)
            trace_close('overlay')
        ui_format = image.Format.FMT_RGB888 if composite else layer.format()

        pressed = False
        key_revision = settings.KEY_REV
        key = load_key()
        next_key_check = time.monotonic() + 2 if not key else None
        config = None
        config_error = 'checkConfig'
        # Capture before reading; a concurrent web save will force a reload.
        loaded_revision = profiles.PROFILE_REV
        try:
            config, _, sounds, volume, margin, policy = identity_config()
            message = tr('vlmReady' if key else 'keyMissing')
        except Exception as error:
            config_error = 'guardProfilesInvalid' if isinstance(error, InvalidProfiles) else 'checkConfig'
            LOG.warning('Guard config failed: %s at %s', config_error, error_location(error))
            message = tr(config_error)
            sounds, volume, margin = {}, 35, 0
            policy = dict(warning_margin=0, entry_frames=3, exit_frames=3,
                          retry_seconds=.5, identity_refresh_seconds=5)
        if not key:
            LOG.warning('Guard disabled: missing MAP key; configure %s', paths.DATA / '.env')
        if detector.model is None:
            LOG.warning('Guard disabled: detector unavailable: %s', detector.error)
        blocker = guard_blocker(detector.model, key, config, config_error)
        print(f"[pet_guard] {message}", flush=True)
        editor = ZoneEditor()
        zone, approach = zone_geometry(editor.bounds if editor.ready else None,
                                       camera_width, camera_height, margin, policy)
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
        confirming_exit = False
        end_reason = 'app exiting'
        stop = threading.Event()
        speaker = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        trace_close('audio worker')
        LOG.info('Preview mode=%s single_pet_confidence=%.2f', mode,
                 policy.get('single_pet_confidence', SINGLE_PET_CONFIDENCE))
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
            layer.show(overlay(image, ui_format, *state))
            return True

        def ui_state(now):
            label = tr('apiReady') if armed else tr('apiIdle')
            if request:
                label = tr('apiWorking', s=int(now-request.sent))
            elif armed and now < guard.scene_retry:
                label = retry_label(guard.scene_status, int(guard.scene_retry-now)+1)
            elif armed and now < guard.request_deadline(now) and guard.due_tracks(guard.last_visible, now):
                label = tr('apiCooldown', s=int(guard.request_deadline(now)-now)+1)
            return (message if message in ('save_error','wav_error') else '', playback is not None,
                    '', armed, label, (editor.ready, editor.drawing, editor.rect),
                    not blocker, request is not None, bool(editor.anchor), blocker)

        def show_preview(frame, state):
            # Never send an isolated controls layer to the IDE. Snapshot encoding
            # and inference have already finished before modifying this frame.
            if frame.format() != ui_format:
                frame = frame.to_format(ui_format)
            if (camera_width, camera_height) != (WIDTH, HEIGHT):
                frame = frame.resize(WIDTH, HEIGHT, image.Fit.FIT_FILL)
            paint_controls(frame, image, *state)
            screen.show(frame, image.Fit.FIT_FILL)

        def show_confirmation():
            result = layer.show(exit_page(image, ui_format, armed, editor.drawing))
            if result is not None and result != err.Err.ERR_NONE:
                raise RuntimeError('Could not display exit confirmation')
            return True

        try:
            while not app.need_exit():
                now = time.monotonic()
                if key_revision != settings.KEY_REV or (next_key_check is not None and now >= next_key_check):
                    key_revision = settings.KEY_REV
                    key = load_key()
                    next_key_check = None if key else now + 2
                    if key:
                        LOG.info('MAP key detected; checking Guard availability')
                        next_overlay = 0
                if not armed and loaded_revision != profiles.PROFILE_REV:
                    with PROFILE_LOCK:
                        try:
                            config, _, sounds, _, _, _ = identity_config()
                            guard.sounds = sounds
                            guard.reset_session()
                            if settings_page is not None:
                                settings_page = PetSettings(paths.ROOT)
                                settings_page.notice = tr('profilesUpdated')
                        except (OSError,ValueError,KeyError,TypeError) as error:
                            config = None
                            config_error = 'guardProfilesInvalid' if isinstance(error, InvalidProfiles) else 'checkConfig'
                            LOG.warning('Guard config reload failed: %s at %s', config_error, error_location(error))
                            message = tr(config_error)
                        loaded_revision = profiles.PROFILE_REV
                blocker = guard_blocker(detector.model, key, config, config_error)
                if now-last_health >= 10:
                    current_offset = clock_offset()
                    if abs(current_offset - offset) >= 5:
                        LOG.warning('Wall clock shift=%+.1fs runtime=%.1fs', current_offset-offset, now-started)
                    offset = current_offset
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
                # The dialog owns touch and display, not the guard loop. Require
                # a fresh press for either choice, even after dragging from Exit.
                exit_now = False
                if confirming_exit:
                    if touch_start and hit_button(x, y, STAY_BUTTON):
                        confirming_exit = False
                        previous, next_overlay = None, 0
                        if editor.drawing:
                            editor.was_down = True  # Ignore Stay until release.
                    elif touch_start and hit_button(x, y, CONFIRM_EXIT_BUTTON):
                        exit_now = True
                    touch_start = tapped = False
                elif touch_start and hit_button(x, y, EXIT_BUTTON):
                    if armed or editor.drawing:
                        # Never accept blind confirmation after a display error.
                        confirming_exit = bool(hardware.call('exit dialog', show_confirmation))
                    else:
                        exit_now = True
                if exit_now:
                    end_reason = 'user exit'
                    stop.set()
                    hardware.call('exit screen', lambda: layer.show(exit_page(image, ui_format, waiting=True)))
                    break
                if settings_page is not None:
                    if touch_start and settings_page.menu and 390 <= x < 620 and 285 <= y < 381:
                        hardware.call('settings display', lambda: layer.show(settings_page.render(image,ui_format,saving=True)))
                    if touch_start and settings_page.tap(x,y,sounds) == 'back':
                        settings_page = None
                        previous, next_overlay = None, 0
                        last_frame = now
                    else:
                        if settings_page.dirty:
                            def show_settings():
                                layer.show(settings_page.render(image, ui_format))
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
                                               not blocker, blocker)
                    action = controls[min(len(controls)-1,x//(WIDTH//len(controls)))][2]
                if editor.drawing and not confirming_exit:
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
                                next_overlay = 0
                                continue
                        with PROFILE_LOCK:
                            if not armed and (loaded_revision != profiles.PROFILE_REV or key_revision != settings.KEY_REV):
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
                        if confirming_exit:
                            continue  # Keep the opaque dialog on either display channel.
                        if composite:
                            hardware.call('display', show_preview, frame, ui_state(now))
                        else:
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
                if not confirming_exit and not composite and now >= next_overlay:
                    state = ui_state(now)
                    if state != previous:
                        if hardware.call('overlay', show_ui, state):
                            previous = state
                    next_overlay = now + 0.2
            LOG.info('User requested exit' if end_reason == 'user exit' else 'MaixPy requested exit (app.need_exit)')
        except BaseException as error:
            end_reason = 'app interrupted' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'app failure'
            LOG.warning('Loop exception=%s%s', error_location(error), exit_signal(error))
            raise
        finally:
            LOG.info('Shutdown: reason=%s stage=%s armed=%s network_pending=%s audio_pending=%s',
                     end_reason, stage, armed, request is not None and not request.future.done(),
                     playback is not None and not playback.done())
            finalize_session(stats, guard, stop, playback, end_reason)
            guard.reset_session()
            LOG.info('Loop ending stage=%s health=%s', stage, process_health())
            print(
                f"[pet_guard] stopped after {time.monotonic() - started:.1f}s",
                flush=True,
            )
