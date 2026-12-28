"""Hardware ownership and resilient device operations."""
from contextlib import contextmanager
import os
import time

from .diagnostics import LOG
from .i18n import tr
from .paths import BUSY, BUSY_OWNER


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
