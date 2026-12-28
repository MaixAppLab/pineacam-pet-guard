"""Bind each background MAP result to its original frame and guard session."""
from concurrent.futures import Future
from dataclasses import dataclass

from .diagnostics import LOG, timing
from .vision import match_scene, strong_single_match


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
        LOG.info('Scene finished status=%s count=%d elapsed=%.1fs',
                 status or 'OK', len(results), now-self.sent)
        guard.api_outcome(status, now)
        if self.generation != guard.generation:
            LOG.info('Obsolete session response ignored')
            return
        timing(f'capture_to_result={now-self.sent:.3f}s')
        if status not in ('', 'No pets'):
            return
        guard.observe_scene(results, self.sent, now)
        matches = match_scene(results, self.boxes, width, height)
        for target, visit, index in self.targets:
            if index not in matches:
                print(f'[pet_guard] #{target.number} no associated VLM observation', flush=True)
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
                print(f'[pet_guard] #{target.number} {phase}: {name}{visibility}', flush=True)
            else:
                reason = guard.rejection(target, visit, self.sent, now, name, True)
                print(f'[pet_guard] #{target.number} snapshot only: {reason}', flush=True)
        for _, detail, center, *_ in results:
            print('[pet_guard] Scene:', detail, center, flush=True)