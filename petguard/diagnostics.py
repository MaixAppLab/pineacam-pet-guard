"""Board health, timing and signal diagnostics."""
from pathlib import Path
import logging
import signal


LOG = logging.getLogger('pet_guard')
LOG.addHandler(logging.NullHandler())
LOG.propagate = False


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
