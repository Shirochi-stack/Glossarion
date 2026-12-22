"""Blu-ray picture subtitles (PGS) for the tests: ffmpeg has no encoder for them, so the ``.sup`` file is written here;
ffmpeg puts it into a video and turns it into the other picture formats (VobSub, DVB)."""
from __future__ import annotations

import struct


def _segment(kind: int, seconds: float, body: bytes) -> bytes:
    return b"PG" + struct.pack(">IIBH", int(round(seconds * 90000)), 0, kind, len(body)) + body


def _run(color: int, length: int) -> bytes:
    if color and length < 3:
        return bytes([color]) * length
    head = 0x80 if color else 0
    size = bytes([head | length]) if length < 64 else struct.pack(">H", ((head | 0x40) << 8) | length)
    return b"\0" + size + (bytes([color]) if color else b"")


def _rle(rows) -> bytes:
    out = bytearray()
    for row in rows:
        start = 0
        for at in range(1, len(row) + 1):
            if at == len(row) or row[at] != row[start]:
                out += _run(row[start], at - start)
                start = at
        out += b"\0\0"
    return bytes(out)


#: palette number: (Y, Cr, Cb, alpha): 1 white, 2 black, 3 half see-through grey
PALETTE = {1: (235, 128, 128, 255), 2: (16, 128, 128, 255), 3: (128, 128, 128, 128)}


def write_sup(path, events, size=(1920, 1080)) -> str:
    """``events``: ``(start, end, x, y, rows)`` with ``rows`` as lists of palette numbers (0 is see-through). ``end``
    None: the next event replaces this one without an empty screen between."""
    width, height = size
    palette = bytes([0, 0]) + b"".join(bytes([n, *color]) for n, color in PALETTE.items())
    out = bytearray()
    for number, (start, end, x, y, rows) in enumerate(events):
        w, h = len(rows[0]), len(rows)
        window = struct.pack(">BBHHHH", 1, 0, x, y, w, h)
        data = struct.pack(">HH", w, h) + _rle(rows)
        header = struct.pack(">HB", 0, 0) + b"\xc0" + (len(data)).to_bytes(3, "big")
        out += _segment(0x16, start, struct.pack(">HHBHBBBB", width, height, 0x10, number * 2, 0x80, 0, 0, 1)
                        + struct.pack(">HBBHH", 0, 0, 0, x, y))
        out += _segment(0x17, start, window) + _segment(0x14, start, palette)
        out += _segment(0x15, start, header + data) + _segment(0x80, start, b"")
        if end is not None:
            out += _segment(0x16, end, struct.pack(">HHBHBBBB", width, height, 0x10, number * 2 + 1, 0, 0, 0, 0))
            out += _segment(0x17, end, window) + _segment(0x80, end, b"")
    with open(path, "wb") as target:
        target.write(bytes(out))
    return str(path)


def box(width: int, height: int, color: int = 1, border: int = 2):
    """A filled box with a black border: a picture without letters."""
    return [[2 if min(x, y, width - 1 - x, height - 1 - y) < border else color for x in range(width)]
            for y in range(height)]


def text_rows(text: str, font_path: str, size: int = 54, outline: int = 3):
    """White letters with a black outline, as discs have them (needs Pillow)."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(font_path, size)
    probe = ImageDraw.Draw(Image.new("L", (8, 8)))
    left, top, right, bottom = probe.multiline_textbbox((0, 0), text, font=font, stroke_width=outline, align="center")
    canvas = Image.new("L", (int(right - left) + 4, int(bottom - top) + 4), 0)
    draw = ImageDraw.Draw(canvas)
    at = (2 - left, 2 - top)
    draw.multiline_text(at, text, font=font, fill=2, stroke_width=outline, stroke_fill=2, align="center")
    fill = Image.new("L", canvas.size, 0)
    ImageDraw.Draw(fill).multiline_text(at, text, font=font, fill=255, align="center")
    inside, around = fill.load(), canvas.load()
    draw_values = [[1 if inside[x, y] > 127 else (2 if around[x, y] else 0) for x in range(canvas.width)]
                   for y in range(canvas.height)]
    return draw_values
