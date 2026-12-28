"""YOLO detections and native ByteTrack association."""
from math import isfinite
from pathlib import Path

from .i18n import tr
from .paths import MAX_DETECTIONS, MIN_SCORE, TARGETS, TRACK_LOW_SCORE


class LocalDetector:
    """Adapter around the documented MaixPy YOLO11 API.

    The model is deliberately optional so Milestone 1 remains usable before a
    YOLO .mud file is copied to the board. Result extraction is kept in one
    place here rather than spread through the display loop.
    """

    def __init__(self, model_path):
        self.model_path = Path(model_path)
        self.model = None
        self.labels = []
        self.error = ""
        if not self.model_path.is_file():
            self.error = tr('modelMissing',path=self.model_path)
            return
        try:
            from maix import nn

            # Associate boxes with the same frame sent to MAP.
            self.model = nn.YOLO11(model=str(self.model_path), dual_buff=False)
            self.labels = list(self.model.labels)
            print(
                f"[pet_guard] YOLO loaded: {self.model_path}, labels={self.labels}",
                flush=True,
            )
        except Exception as error:
            self.model = None
            self.error = tr('modelFailed',error=type(error).__name__)
            print(f"[pet_guard] {self.error}: {error}", flush=True)

    def _result(self, item):
        try:
            score = float(item.score)
            class_id = int(item.class_id)
            x, y, w, h = int(item.x), int(item.y), int(item.w), int(item.h)
        except (TypeError, ValueError, OverflowError):
            return None
        if not isfinite(score) or not 0 <= score <= 1 or w <= 0 or h <= 0:
            return None
        label = self.labels[class_id] if 0 <= class_id < len(self.labels) else str(class_id)
        return dict(label=label.lower(), score=score, x=x, y=y, w=w, h=h)

    def detect(self, frame):
        if self.model is None:
            return []
        found = self.model.detect(frame, conf_th=TRACK_LOW_SCORE, iou_th=0.45)
        results = []
        for item in found or []:
            result = self._result(item)
            if result and result["score"] >= TRACK_LOW_SCORE and result["label"] in TARGETS:
                result = clipped_box(result, frame.width(), frame.height())
                if result:
                    results.append(result)
        return filter_pet_boxes(results)


def clipped_box(box, width, height):
    x, y = max(0, box['x']), max(0, box['y'])
    right, bottom = min(width, box['x']+box['w']), min(height, box['y']+box['h'])
    if right <= x or bottom <= y:
        return None
    return dict(box, x=x, y=y, w=right-x, h=bottom-y)


def overlap(a, b):
    def span(axis, size):
        return max(0, min(a[axis]+a[size], b[axis]+b[size]) - max(a[axis], b[axis]))
    area = span('x', 'w') * span('y', 'h')
    return area / max(1, a['w']*a['h'] + b['w']*b['h'] - area)


def filter_pet_boxes(boxes):
    """Drop only weak near-identical hypotheses for an already strong box.

    The lower YOLO cutoff helps ByteTrack during misses but a competing class
    on almost identical pixels isn't independent crossing evidence. Keep all
    strong competitors and weaker boxes with genuinely different extents.
    """
    kept = []
    for box in sorted(boxes, key=lambda b: b['score'], reverse=True):
        if box['score'] < MIN_SCORE and any(b['score'] >= MIN_SCORE and overlap(b, box) >= .85 for b in kept):
            continue
        kept.append(box)
        if len(kept) == MAX_DETECTIONS:
            break
    return kept


def decisive_best(scores):
    ranked = sorted(enumerate(scores), key=lambda pair: pair[1], reverse=True)
    if not ranked or ranked[0][1] < .25:
        return None
    if len(ranked) > 1 and ranked[0][1]-ranked[1][1] < .12:
        return None
    return ranked[0][0]


class NativeByteTracker:
    """MaixPy's native ByteTrack handles motion prediction and association.

    Only map an updated native track back to a uniquely supported input box.
    Lost/predicted positions never become zone observations. Cat and dog use a
    single association class so a flickering species label cannot split an ID.
    """
    def __init__(self, module=None):
        if module is None:
            from maix import tracker as module
        self.module = module
        self.reset()

    def reset(self):
        self.engine = self.module.ByteTracker(
            max_lost_buff_num=30, track_thresh=MIN_SCORE,
            high_thresh=MIN_SCORE, match_thresh=0.8, max_history=2)

    def update(self, boxes):
        objects = [self.module.Object(b['x'], b['y'], b['w'], b['h'], 0, b['score']) for b in boxes]
        native = self.engine.update(objects)
        current = []
        for item in native:
            if item.lost or not item.history:
                continue
            latest = item.history[-1]
            rect = dict(x=latest.x, y=latest.y, w=latest.w, h=latest.h)
            current.append((int(item.id), rect))
        scores = [[overlap(rect, b) for b in boxes] for _, rect in current]
        assignments = []
        for i, (number, _) in enumerate(current):
            j = decisive_best(scores[i])
            if j is None:
                continue
            if decisive_best([row[j] for row in scores]) != i:
                continue
            assignments.append((number, j))
        return assignments
