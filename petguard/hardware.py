"""Hardware ownership and resilient device operations."""
from contextlib import contextmanager
import fcntl
import os
import stat
import time

from . import paths
from .diagnostics import LOG
from .i18n import tr
from .paths import BUSY, BUSY_OWNER
from .profiles import atomic_bytes


def _read_record(path, limit):
    try:
        entry = path.lstat()
        if stat.S_ISREG(entry.st_mode) and 0 < entry.st_size <= limit:
            return path.read_bytes()
    except FileNotFoundError:
        pass
    return None


def _record(pid, entry):
    return pid + f' {entry.st_ino} {entry.st_ctime_ns}'.encode('ascii')


def _marker_record():
    """Bind the PID to this particular shared file, not just its pathname."""
    try:
        entry = BUSY.lstat()
        pid = _read_record(BUSY, 10)
        if pid and pid.isdigit() and 1 < int(pid) <= 2147483647:
            return _record(pid, entry)
    except FileNotFoundError:
        pass
    return None


def _recover_marker(receipt):
    record = _marker_record()
    if not record:
        return
    pid = record.split()[0]
    # Previous releases kept only a PID in /tmp. Never infer ownership
    # from the shared PID alone if a reboot removed that evidence.
    legacy = not receipt.exists() and _read_record(BUSY_OWNER, 10) == pid
    if not legacy and _read_record(receipt, 128) != record:
        LOG.warning('Hardware reservation pid=%s not verified as Pet Guard', int(pid))
        return
    try:
        os.kill(int(pid), 0)  # Existence check only. A reused PID also blocks recovery.
    except ProcessLookupError:
        if _marker_record() == record:
            BUSY.unlink()
            LOG.info('Recovered stale Pet Guard reservation pid=%s', int(pid))
    except PermissionError:
        pass


@contextmanager
def _busy_marker():
    """Reserve the shared camera/audio resources for this process."""
    paths.DATA.mkdir(mode=0o700, parents=True, exist_ok=True)
    receipt = paths.DATA / 'busy.owner'
    # Serialize recovery across Pet Guard launches. The OS releases this
    # advisory lock even on forced termination; other apps still use BUSY.
    with (paths.DATA / 'busy.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(tr('hardwareBusy', path=BUSY)) from None
        _recover_marker(receipt)
        try:
            marker = BUSY.open('xb')
        except FileExistsError:
            raise RuntimeError(tr('hardwareBusy', path=BUSY)) from None
        with marker:
            pid = str(os.getpid()).encode('ascii')
            marker.write(pid)
            marker.flush()
            record = _record(pid, os.fstat(marker.fileno()))
        try:
            atomic_bytes(receipt, record)
            if _read_record(BUSY_OWNER, 10) is not None:
                BUSY_OWNER.unlink(missing_ok=True)
            yield
        finally:
            if _marker_record() == record:
                BUSY.unlink()
            if _read_record(receipt, 128) == record:
                receipt.unlink(missing_ok=True)


def open_touch(touchscreen):
    """Allow the touchscreen device a short time to appear after app startup."""
    for attempt in range(4):
        try:
            return touchscreen.TouchScreen()
        except RuntimeError as error:
            if "Can't find touch screen device" not in str(error) or attempt == 3:
                raise
            time.sleep(0.25)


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
