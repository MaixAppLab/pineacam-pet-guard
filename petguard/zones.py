"""Touchscreen zone editing and camera-coordinate geometry."""
import json
import os
import tempfile

from .paths import DRAW_BOTTOM, HEADER_HEIGHT, HEIGHT, WIDTH


class ZoneEditor:
    """Touch coordinates are screen pixels; saved coordinates are normalized."""
    def __init__(self, path):
        self.path = path
        self.ready = False
        self.drawing = False
        self.anchor = None
        self.rect = None
        self.was_down = False
        self.bounds = None
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            self.bounds = configured_zone(data)
            self.ready = self.bounds is not None
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def begin(self):
        self.drawing = True
        self.anchor = self.rect = None
        self.was_down = True  # Don't treat the activating button as a drag.

    def cancel(self):
        self.drawing = False
        self.anchor = self.rect = None

    def touch(self, x, y, down):
        if down and not self.was_down and 0 <= x < WIDTH and HEADER_HEIGHT <= y <= DRAW_BOTTOM:
            self.anchor = (x, y)
            self.rect = None
        if self.anchor and down:
            x, y = max(0, min(WIDTH-1, x)), max(HEADER_HEIGHT, min(DRAW_BOTTOM, y))
            ax, ay = self.anchor
            self.rect = (min(ax,x), min(ay,y), max(ax,x), max(ay,y))
        if self.was_down and not down and self.anchor:
            self.anchor = None
            if self.rect is None or self.rect[2]-self.rect[0] < 32 or self.rect[3]-self.rect[1] < 32:
                self.rect = None
        self.was_down = down

    def save(self):
        if self.anchor or self.rect is None:
            raise ValueError('Draw a rectangle first')
        data = json.loads(self.path.read_text(encoding='utf-8'))
        bounds = [n / size for n, size in zip(self.rect, (WIDTH,HEIGHT,WIDTH,HEIGHT))]
        data.update(zone=bounds, zone_defined=True)
        temp = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent, delete=False) as f:
                temp = f.name
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.write('\n')
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp, self.path)
        finally:
            if temp and os.path.exists(temp):
                os.unlink(temp)
        self.bounds = bounds
        self.ready = True
        self.cancel()
        return bounds


def zone_geometry(bounds, width, height, margin, policy):
    if bounds is None:
        return None, None
    l,t,r,b = (round(n*s) for n,s in zip(bounds, (width,height,width,height)))
    dx, dy = round(width*policy['warning_margin']), round(height*policy['warning_margin'])
    zone = (max(0,l-dx), max(0,t-dy), min(width,r+dx), min(height,b+dy))
    approach = None
    if margin:
        dx,dy = round(width*margin), round(height*margin)
        approach = (min(zone[0],max(0,l-dx)), min(zone[1],max(0,t-dy)),
                    max(zone[2],min(width,r+dx)), max(zone[3],min(height,b+dy)))
    return zone, approach


def touches_zone(box, zone, margin=0):
    if zone is None:
        return False
    l, t, r, b = zone
    return (box['w'] > 0 and box['h'] > 0 and box['x'] < r + margin
            and box['x'] + box['w'] > l - margin and box['y'] < b + margin
            and box['y'] + box['h'] > t - margin)


def configured_zone(settings):
    """Only explicitly confirmed normalized rectangles can arm guard mode."""
    if settings.get('zone_defined') is not True:
        return None
    bounds = settings.get('zone')
    if (not isinstance(bounds, list) or len(bounds) != 4
            or any(type(n) not in (int, float) for n in bounds)
            or not (0 <= bounds[0] < bounds[2] <= 1 and 0 <= bounds[1] < bounds[3] <= 1)):
        raise ValueError('Invalid saved zone')
    return bounds
