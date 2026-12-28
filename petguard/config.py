"""Private key loading and validated runtime configuration."""
from pathlib import Path
import json
import os

from . import paths
from .paths import SINGLE_PET_CONFIDENCE, TARGETS
from .profiles import cue_paths, effective_pets, profile_path
from .zones import configured_zone


def load_key():
    """Load local key/value settings without logging or transmitting secrets.

    This intentionally avoids a third-party dotenv dependency. Existing
    environment variables win, and only simple KEY=value lines are accepted.
    The API key is used later only as an HTTP Authorization header; it is never
    included in a model prompt or printed.
    """
    key = os.getenv("PET_GUARD_API_KEY", "").strip()
    if key:
        return key
    candidates = (
        Path(os.getenv("PET_GUARD_ENV_FILE", "")) if os.getenv("PET_GUARD_ENV_FILE") else None,
        paths.DATA / ".env",
        paths.ROOT / ".env",
    )
    for path in candidates:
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
                    return value.strip("\"'")
        except (OSError, UnicodeError):
            # A missing/unreadable optional env file must not stop the camera
            # smoke test. The API layer will report a missing key later.
            continue
    return ""


def identity_config():
    root = paths.ROOT
    config_root = root / 'config'
    pet_file = profile_path(root)
    pets = effective_pets(pet_file, paths.DATA / 'permissions.json')
    print(f'[pet_guard] Pet profiles: {pet_file.resolve()}', flush=True)
    settings = json.loads((config_root / 'policy.json').read_text(encoding='utf-8'))
    zone = configured_zone(settings)
    volume = settings.get('volume', 35)
    if type(volume) is not int or not 0 <= volume <= 100:
        raise ValueError('Invalid volume')
    sounds = {}
    template = (root / "prompts/pet_identity.txt").read_text(encoding="utf-8")
    names = {}
    for pet in pets:
        name, species = pet["name"], pet["species"]
        if not name or name in names or name == "unknown" or species not in TARGETS:
            raise ValueError("Invalid pet")
        names[name] = species
        if type(pet['allowed']) is not bool:
            raise ValueError('allowed must be boolean')
        if not pet['allowed']:
            sounds[name] = cue_paths(root, pet)
    if not names or template.count("{{PETS_JSON}}") != 1 or 'center_1000' not in template:
        raise ValueError("Invalid configuration")
    profiles = [{k: pet[k] for k in ('name', 'species', 'colors', 'size', 'description')} for pet in pets]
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
                 'max_requests_per_minute': (1,120), 'single_pet_confidence': (.80,1)}.get(field, (1,10))
        if type(value) not in (int, float) or not limit[0] <= value <= limit[1]:
            raise ValueError('Invalid policy setting')
        if (field.endswith('_frames') or field == 'max_requests_per_minute') and type(value) is not int:
            raise ValueError('Expected integer frames')
        defaults[field] = value
    return (prompt, names), zone, sounds, volume, margin, defaults
