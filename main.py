"""MaixVision and PineaCam application entry point."""
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    # MaixVision may transfer the launcher and assets but omit Python packages.
    code = root if (root / 'petguard/__init__.py').is_file() else Path('/root/.local/share/pet_guard/code')
    if not (code / 'petguard/__init__.py').is_file():
        raise RuntimeError('Missing petguard package. Sync the complete project or see README.')
    sys.path.insert(0, str(code))
    from petguard import paths
    paths.ROOT = root
    from petguard.runtime import start
    start()


if __name__ == '__main__':
    main()
