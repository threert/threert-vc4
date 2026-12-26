"""Icons, rings and words of the screen controls, as the alpha of one picture:
out/edinburgh/glyphs.raw. src/play/hud.rs has the same places.
  uv run --with resvg-py --with pillow --with numpy python scenes/edinburgh/hud.py"""
import io
import struct
from pathlib import Path

import numpy as np
import resvg_py
from PIL import Image

OUT = Path(__file__).resolve().parents[2] / "out/edinburgh"
SIZE = 512
# 24 x 24, stroked; the first seven are the web version's.
ICONS = [
    ("night", "M21 14A9.2 9.2 0 0 1 10 3a9.2 9.2 0 1 0 11 11Z"),
    ("weather", "M6 15a4 4 0 0 1 0-8 6 6 0 0 1 11.5 1A3.5 3.5 0 0 1 18 15H6Zm2 3-1 2m6-2-1 2m6-2-1 2"),
    ("lights", "M9 17c0-3-4-4-4-8a7 7 0 0 1 14 0c0 4-4 5-4 8zM10 21h4"),
    ("run", "m5 7 5 5-5 5m8-10 5 5-5 5"),
    ("view", "M3 8h4l2-3h6l2 3h4v11H3z M15.5 13a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0"),
    ("tour", "M7 4v16l13-8z"),
    ("next", "M5 4v16l12-8zM20 4v16"),
    ("exit", "M6 6l12 12M18 6L6 18"),
    ("car", "M3 15v-2.5l2.6-1L8.4 8h6.4l3.6 3.4 2.6 1V15zM8.8 16a1.9 1.9 0 1 1-3.8 0 1.9 1.9 0 1 1 3.8 0M19 16a1.9 1.9 0 1 1-3.8 0 1.9 1.9 0 1 1 3.8 0"),
    ("beams", "M10 6c5 0 8 2.700 8 6s-3 6-8 6zM7 8.500L3 9.500M7 12H3M7 15.500l-4 1"),
]
WORDS = ["Night", "Weather", "Lights", "Run", "View", "Tour", "Next", "Exit", "Tesla", "Beams"]
STOPS = ["Royal Mile", "The arcade", "Parliament Square", "High Street", "Cathedral porch", "St Giles’ Cathedral", "Tron Kirk", "The east end", "The close"]
FONT = "font-family='Avenir Next, Helvetica Neue, sans-serif'"

parts = []
for n, (_, path) in enumerate(ICONS):
    x, y = n % 8 * 64, n // 8 * 64
    parts.append(f"<g transform='translate({x + 8} {y + 8}) scale(2)'><path d='{path}' fill='none' stroke='#fff' stroke-width='1.7' stroke-linecap='round' stroke-linejoin='round'/></g>")
parts.append("<circle cx='64' cy='192' r='62.500' fill='#fff'/>")
parts.append("<circle cx='192' cy='192' r='61' fill='none' stroke='#fff' stroke-width='2.500'/>")
for n, word in enumerate(WORDS):
    x, y = 256 + n % 2 * 128, 128 + n // 2 * 24
    parts.append(f"<text x='{x + 64}' y='{y + 17.5}' font-size='17' font-weight='600' text-anchor='middle' fill='#fff' {FONT}>{word}</text>")
for n, word in enumerate(STOPS):
    x, y = n % 2 * 256, 256 + n // 2 * 48
    parts.append(f"<text x='{x + 128}' y='{y + 33}' font-size='27' font-weight='600' text-anchor='middle' fill='#fff' {FONT}>{word}</text>")
svg = f"<svg xmlns='http://www.w3.org/2000/svg' width='{SIZE}' height='{SIZE}'>{''.join(parts)}</svg>"
image = np.asarray(Image.open(io.BytesIO(bytes(resvg_py.svg_to_bytes(svg_string=svg)))).convert("RGBA"))
assert image.shape == (SIZE, SIZE, 4)
# `la8` has its luminance from the first channel and its alpha from the second.
image = np.dstack([np.full((SIZE, SIZE), 255, "u1"), image[..., 3], image[..., 3], image[..., 3]])
(OUT / "glyphs.raw").write_bytes(struct.pack("<III", SIZE, SIZE, 1) + image.tobytes())
