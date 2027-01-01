"""Bind each background MAP result to its original frame and guard session."""
from concurrent.futures import Future
from dataclasses import dataclass

from .diagnostics import LOG, process_health, timing
from .vision import match_scene, strong_single_match


def _report(message):
    LOG.info('%s', message)
    print('[pet_guard]', message, flush=True)


@dataclass(frozen=True)
class Observation:
    future: Future
    generation: int
    sent: float
    boxes: tuple
    targets: tuple

    @classmethod
    def submit(cls, executor, identify, jpeg, key, config, guard, now, detections, visible):
        # The native camera frame never crosses the worker boundary. Snapshot
        # mutable geometry before the tracker updates it on the next frame.
        indices = {id(box): i for i, box in enumerate(detections)}
        targets = tuple((p, p.visit, indices[id(p.box)]) for p in visible)
        boxes = tuple(dict(box) for box in detections)
        future = executor.submit(identify, jpeg, key, config)
        return cls(future, guard.generation, now, boxes, targets)

    def apply(self, guard, now, visible, detections, config, width, height, threshold):
        try:
            results, status = self.future.result()
        except Exception as error:
            LOG.error('API worker failed: %s', type(error).__name__)
            results, status = [], 'API worker failed'
        LOG.info('Scene finished status=%s count=%d elapsed=%.1fs health=%s',
                 status or 'OK', len(results), now-self.sent, process_health())
        guard.api_outcome(status, now)
        if self.generation != guard.generation:
            LOG.info('Obsolete session response ignored')
            return
        timing(f'capture_to_result={now-self.sent:.3f}s')
        _report(f'Tracking: captured={[p.number for p, _, _ in self.targets]} '
                f'visible_now={[p.number for p in visible]} '
                f'YOLO_boxes={len(self.boxes)}->{len(detections)}')
        if status not in ('', 'No pets'):
            return
        for _, detail, center, *_ in results:
            _report(f'VLM: {detail} center={center}')
        guard.observe_scene(results, self.sent, now)
        matches = match_scene(results, self.boxes, width, height)
        for target, visit, index in self.targets:
            box = self.boxes[index]
            state = 'visible' if target in visible else 'retained' if target in guard.tracks else 'lost'
            _report(f'#{target.number} captured={box["label"]}/{box["score"]:.2f} '
                    f'xywh=({box["x"]},{box["y"]},{box["w"]},{box["h"]}) '
                    f'now={state} last_seen={now-target.seen:.2f}s ago '
                    f'gap={target.missed_at >= self.sent} overlap={target.ambiguous_at >= self.sent}')
            if index not in matches:
                _report(f'#{target.number} no associated VLM observation')
                continue
            name = matches[index]
            strong = (len(visible) == 1 and visible[0] is target and len(detections) == 1
                      and target.box['label'] == config[1].get(name)
                      and strong_single_match(results, self.boxes, config[1], width, height, threshold))
            if guard.accept(target, visit, self.sent, now, name, True, strong_single=strong):
                if name == 'unknown':
                    target.retry = now + guard.retry_seconds
                visibility = '' if target in visible else ' (retained track; audio waits for visibility)'
                phase = 'confirmed' if target.name != 'unknown' else ('candidate 1/2' if name != 'unknown' else 'uncertain')
                _report(f'#{target.number} {phase}: {name!r}{visibility} '
                        f'strong_single={strong} single_min={threshold:.0%}')
            else:
                reason = guard.rejection(target, visit, self.sent, now, name, True)
                _report(f'#{target.number} snapshot only: {reason}')