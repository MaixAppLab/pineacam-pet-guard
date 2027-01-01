"""Private key loading and validated runtime configuration."""
from pathlib import Path
import json
import os

from . import paths
from .paths import MIN_IDENTITY_CONFIDENCE, SINGLE_PET_CONFIDENCE, TARGETS
from .profiles import cue_paths, effective_pets, profile_path
from .traits import species_id, size_id


def display_mode(root):
    """Installed apps always use hardware layers, even with a development policy."""
    if root.is_relative_to('/maixapp/apps'):
        return 'prod'
    try:
        data = json.loads((root / 'config/policy.json').read_text(encoding='utf-8'))
        mode = data.get('display_mode', 'dev')
    except (OSError, ValueError, AttributeError):
        return 'dev'
    if mode not in ('dev', 'prod'):
        print('[pet_guard] Invalid display_mode; using dev', flush=True)
        return 'dev'
    return mode


KEY_REV = 0  # Web updates are serialized with Guard activation by PROFILE_LOCK.


def load_key():
    return key_info()[0]


def key_info():
    """Load local key/value settings without logging or transmitting secrets.

    This intentionally avoids a third-party dotenv dependency. Existing
    environment variables win, and only simple KEY=value lines are accepted.
    The API key is used later only as an HTTP Authorization header; it is never
    included in a model prompt or printed.
    """
    key = os.getenv("PET_GUARD_API_KEY", "").strip()
    if key:
        return key, True
    candidates = (
        Path(os.getenv("PET_GUARD_ENV_FILE", "")) if os.getenv("PET_GUARD_ENV_FILE") else None,
        paths.DATA / ".env",
        paths.ROOT / ".env",
    )
    for index, path in enumerate(candidates):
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
                    return value.strip("\"'"), index == 0 and path != paths.DATA / '.env'
        except (OSError, UnicodeError):
            # A missing/unreadable optional env file must not stop the camera
            # smoke test. The API layer will report a missing key later.
            continue
    return "", False


class InvalidProfiles(ValueError):
    """A profile or permission file, rather than the global policy, failed."""


def _identity_profiles(root):
    try:
        return _read_profiles(root)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise InvalidProfiles('Invalid pet profiles') from error


def _read_profiles(root):
    pet_file = profile_path(root)
    pets = effective_pets(pet_file, paths.DATA / 'permissions.json')
    print(f'[pet_guard] Pet profiles: {pet_file.resolve()}', flush=True)
    sounds = {}
    names = {}
    for pet in pets:
        name, species = pet["name"], species_id(pet["species"])
        if size_id(pet['size']) not in ('small', 'medium', 'large'):
            raise ValueError('Invalid pet size')
        if not name or name in names or name == "unknown" or species not in TARGETS:
            raise ValueError("Invalid pet")
        names[name] = species
        if type(pet['allowed']) is not bool:
            raise ValueError('allowed must be boolean')
        if not pet['allowed']:
            sounds[name] = cue_paths(root, pet)
    if not names:
        raise ValueError('No profiles')
    profiles = [{k: pet[k] for k in ('name', 'species', 'colors', 'size', 'description')} for pet in pets]
    return profiles, names, sounds


def identity_config():
    root = paths.ROOT
    profiles, names, sounds = _identity_profiles(root)
    settings = json.loads((root / 'config/policy.json').read_text(encoding='utf-8'))
    volume = settings.get('volume', 35)
    if type(volume) is not int or not 0 <= volume <= 100:
        raise ValueError('Invalid volume')
    template = (root / "prompts/pet_identity.txt").read_text(encoding="utf-8")
    if template.count("{{PETS_JSON}}") != 1 or 'center_1000' not in template:
        raise ValueError("Invalid configuration")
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
                 'max_requests_per_minute': (1,120), 'single_pet_confidence': (MIN_IDENTITY_CONFIDENCE,1)}.get(field, (1,10))
        if type(value) not in (int, float) or not limit[0] <= value <= limit[1]:
            raise ValueError('Invalid policy setting')
        if (field.endswith('_frames') or field == 'max_requests_per_minute') and type(value) is not int:
            raise ValueError('Expected integer frames')
        defaults[field] = value
    # Keep the existing result shape, but never restore a legacy policy zone.
    return (prompt, names), None, sounds, volume, margin, defaults
