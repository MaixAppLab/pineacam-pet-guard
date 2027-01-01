"""Interactive, camera-local MAP credential setup over an SSH terminal."""
from getpass import GetPassWarning, getpass
import warnings

from . import paths
from .profiles import atomic_bytes


def save_key(key):
    if not isinstance(key, str):
        raise ValueError('Invalid key format')
    key = key.strip()
    if not key or len(key) > 4096 or not key.isascii() or not key.isprintable() or ' ' in key or key.strip('\"\'') != key:
        raise ValueError('Invalid key format')
    target = paths.DATA / '.env'
    if target.is_symlink():
        raise OSError('Refusing to replace a symbolic link.')
    original = target.read_text(encoding='utf-8') if target.exists() else ''
    lines = original.splitlines()
    keep = [line for line in lines if line.partition('=')[0].strip() != 'PET_GUARD_API_KEY']
    keep.append('PET_GUARD_API_KEY=' + key)
    atomic_bytes(target, ('\n'.join(keep) + '\n').encode('utf-8'))


def main():
    target = paths.DATA / '.env'
    if target.is_symlink():
        raise SystemExit('Refusing to replace a symbolic link.')
    if target.exists() and any(line.partition('=')[0].strip() == 'PET_GUARD_API_KEY'
                               for line in target.read_text(encoding='utf-8').splitlines()):
        if input('Replace existing MAP key? [y/N] ').strip().lower() != 'y':
            return
    with warnings.catch_warnings():
        warnings.simplefilter('error', GetPassWarning)
        try:
            key = getpass('MAP API key (hidden, without Bearer): ').strip()
        except GetPassWarning:
            raise SystemExit('Use an interactive SSH terminal with hidden input.') from None
    try:
        save_key(key)
    except ValueError:
        raise SystemExit('Invalid key format. Nothing saved.') from None
    print('MAP key saved on this camera. No API request was made.')


if __name__ == '__main__':
    main()