"""Application assets, board storage and shared constants."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent


WIDTH = 640
HEIGHT = 480
HEADER_HEIGHT = 40
DRAW_BOTTOM = 420
BUTTON_TOP = 430
BUSY = Path("/maixapp/modelbest/run/busy")
BUSY_OWNER = Path("/tmp/pet_guard.busy.owner")
MODEL = Path(os.getenv("PET_GUARD_MODEL", "/root/models/yolo11n.mud"))
MIN_SCORE = 0.45
MIN_IDENTITY_CONFIDENCE = 0.70
SINGLE_PET_CONFIDENCE = MIN_IDENTITY_CONFIDENCE
TRACK_LOW_SCORE = 0.10
TARGETS = {"cat", "dog"}
DATA = Path("/root/.local/share/pet_guard")


VLM = "MiniCPM-V-4.7-35B-A3B"
APPROACH_TTL = 12
TRACK_RETENTION = 1.0
MAX_DETECTIONS = 16
MAX_TRACKS = 32
