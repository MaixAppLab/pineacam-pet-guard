"""Render the original Pet Guard paw/shield icon with Python's standard library.

Run from any directory: python3 /path/to/tools/build_icon.py
The output replaces the root icon.png. No downloaded artwork or fonts are used.
"""
from pathlib import Path
import struct
import zlib

SIZE = 128
SCALE = 4
SHIELD = ((64, 20), (101, 34), (100, 63), (94, 82),
          (80, 98), (64, 108), (48, 98), (34, 82), (28, 63), (27, 34))


def polygon(x, y, points):
    inside = False
    previous = points[-1]
    for current in points:
        ax, ay = previous
        bx, by = current
        if (ay > y) != (by > y) and x < (bx-ax)*(y-ay)/(by-ay)+ax:
            inside = not inside
        previous = current
    return inside


def ellipse(x, y, cx, cy, rx, ry):
    return ((x-cx)/rx)**2 + ((y-cy)/ry)**2 <= 1


def sample(x, y):
    # Rounded forest tile with a subtle diagonal gradient.
    corner_x = min(102, max(26, x))
    corner_y = min(102, max(26, y))
    if (x-corner_x)**2 + (y-corner_y)**2 > 24**2:
        return (0, 0, 0, 0)
    t = (x+y)/256
    color = (round(35-14*t), round(83-30*t), round(67-20*t), 255)
    if polygon(x, y, SHIELD):
        color = (155, 217, 183, 255)
        # Inset shield: leave a clean four-pixel border.
        inner = tuple((64+(px-64)*.89, 63+(py-63)*.89) for px, py in SHIELD)
        if polygon(x, y, inner):
            color = (25, 62, 54, 255)
    # Four toe pads and a broad central paw pad.
    pads = ((43, 57, 6, 9), (57, 46, 6, 9), (72, 46, 6, 9),
            (85, 57, 6, 9), (64, 77, 18, 13), (64, 69, 12, 12))
    if any(ellipse(x, y, *pad) for pad in pads):
        color = (245, 245, 238, 255)
    return color


def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind+data))


def render():
    raw = bytearray()
    for y in range(SIZE):
        raw.append(0)
        for x in range(SIZE):
            samples = [sample(x+(sx+.5)/SCALE, y+(sy+.5)/SCALE)
                       for sy in range(SCALE) for sx in range(SCALE)]
            alpha = sum(p[3] for p in samples)
            rgb = [round(sum(p[c]*p[3] for p in samples)/alpha) if alpha else 0 for c in range(3)]
            raw.extend((*rgb, round(alpha/(SCALE*SCALE))))
    return (b'\x89PNG\r\n\x1a\n'
            + chunk(b'IHDR', struct.pack('>IIBBBBB', SIZE, SIZE, 8, 6, 0, 0, 0))
            + chunk(b'IDAT', zlib.compress(raw, 9)) + chunk(b'IEND', b''))


if __name__ == '__main__':
    output = Path(__file__).resolve().parents[1] / 'icon.png'
    output.write_bytes(render())
    print(f'Created {output} ({SIZE}x{SIZE} RGBA)')