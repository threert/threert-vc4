"""The textures of EdinburghRT's street for `vc4rt tex` and for vita.py: each one's levels as raw RGBA in `out/edinburgh`.

The street itself comes from the prepared scene (tools/edinburgh.sh). The port's cook has written what the walk paints at
start: the curtains and the size of their picture (`out/vita/cook`).

    uv run --with numpy --with scipy --with pillow python scenes/edinburgh/cook.py <port>
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates

ROOT = Path(sys.argv[1]).resolve()
MADE = ROOT / "out/vita/cook"
SRC = ROOT / "walk/scene"
OUT = Path(__file__).resolve().parents[2] / "out/edinburgh"
OUT.mkdir(parents=True, exist_ok=True)


def levels(name, image, encode, count=None):
    """Writes the levels of `image` (linear floats, h x w x 4), encoded."""
    h, w = image.shape[:2]
    with open(OUT / f"{name}.raw", "wb") as file:
        n = count or int(np.log2(min(w, h))) - 1
        file.write(struct.pack("<III", w, h, n))
        for _ in range(n):
            file.write(np.rint(encode(image).clip(0, 1) * 255).astype("u1").tobytes())
            image = 0.25 * (image[::2, ::2] + image[1::2, ::2] + image[::2, 1::2] + image[1::2, 1::2])


def srgb(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def load(name, size=None, mode="RGB"):
    image = Image.open(SRC / f"{name}.jpg").convert(mode)
    if size:
        image = image.resize((size, size), Image.Resampling.BOX)
    return np.asarray(image, "f4") / 255


def opaque(rgb):
    return np.dstack([rgb, np.ones(rgb.shape[:2], "f4")]).astype("f4")


# The part of the city with surveyed paving: x, y, width, height in metres.
BASIN = (-80, 278, 160, 104)


def basins():
    """Where water stands: walk/pavement.ts, `retention`, at 1024 x 1024."""
    grid = json.loads((SRC / "paving-height.json").read_text())
    heights = np.fromfile(SRC / "paving-height.bin", "<u2").reshape(grid["height"], grid["width"]).astype("f4")
    s = grid["scale"]
    x0, y0 = int((BASIN[0] - grid["ox"]) * s), int((BASIN[1] - grid["oy"]) * s)
    y, x = np.mgrid[y0 : y0 + BASIN[3] * s, x0 : x0 + BASIN[2] * s]
    here = heights[y, x]

    def bowl(metres):
        d = max(1, round(metres * s))
        return (heights[y - d, x] + heights[y + d, x] + heights[y, x - d] + heights[y, x + d]) / 4 - here

    level = 0.5 + (bowl(0.265) / 12).clip(-0.29, 0.29) + (bowl(0.675) / 55).clip(-0.204, 0.204)
    # The slow variation the material adds, from the road's grain.
    grain = load("road-n")[:, :, 0]
    yy, xx = y / s + grid["oy"], x / s + grid["ox"]
    u, v = [(a * 0.696 * 0.154 * grain.shape[0]).astype(int) % grain.shape[0] for a in (xx * 0.8 + yy * 0.6, yy * 0.8 - xx * 0.6)]
    level += (grain[v, u] - 0.5) * 2.7
    level = np.where(here > 0, level, 0.5).clip(0, 1)
    image = Image.fromarray(np.rint(level * 255).astype("u1")).resize((1024, 1024), Image.Resampling.BILINEAR)
    levels("basin", opaque(np.repeat(np.asarray(image, "f4")[:, :, None] / 255, 3, 2)), lambda x: x)


# Exponents that soften the stains of the stone: without anisotropic filtering
# and at 720 lines they would flicker.
CONTRAST = {"kirk": 0.55, "stone": 0.7}


def textures():
    root = lambda x: np.sqrt(np.maximum(x, 0))
    for tag in ("blocks", "roof", "rubble", "plaster", "stone", "kirk", "road", "flags", "paving"):
        colour = srgb(load(tag, 1024))
        # Grey detail around a mean of one half: the vertices carry the hue.
        # The material multiplies by two.
        colour = colour ** CONTRAST.get(tag, 0.9)
        levels(tag, opaque(colour * (0.5 / colour.mean())), lambda x: root(x) if x.shape[2] == 4 else x)
        ground = tag in ("road", "flags", "paving")
        n = load(f"{tag}-n", 1024 if ground else 512) * 2 - 1
        rough = load(f"{tag}-r", 1024, "L") if ground else np.zeros(n.shape[:2])
        # x and y of the normal, and the roughness for the ground.
        levels(f"{tag}-n", np.dstack([n[:, :, 0] * 0.5 + 0.5, n[:, :, 1] * 0.5 + 0.5, rough, np.ones(n.shape[:2])]).astype("f4"), lambda x: x)
    fronts = srgb(np.asarray(Image.open(SRC / "fronts.jpg").convert("RGB"), "f4") / 255)
    levels("fronts", opaque(fronts), root)
    w, h = json.loads((MADE / "street.json").read_text())["cloth"]
    cloth = np.fromfile(MADE / "fabric.rgba", "u1").reshape(h, w, 4)[:, :, :3]
    print("cloth", w, h, cloth.mean((0, 1)))
    cloth = Image.fromarray(cloth).resize((512, 512), Image.Resampling.BILINEAR)
    levels("fabric", opaque(srgb(np.asarray(cloth, "f4") / 255)), root)
    basins()
    sky()


def sky():
    clouds = np.fromfile(SRC / "clouds.bin", "<f2").reshape(1024, 2048, 4)[:, :, :3].astype("f4")
    print("clouds", clouds.min(), clouds.mean((0, 1)), clouds.max())
    # Above the horizon. Brightness beyond 4 belongs to the sun, which the sky
    # material draws.
    dome = np.minimum(clouds[512:], 4) / 4
    levels("clouds", opaque(dome), np.sqrt, 1)
    # For the cars' coat: the same dome in a disc, the zenith in the middle and
    # the horizon at the rim. Neighbours in a mirror read far apart, and small
    # levels keep those reads in the cache.
    size, fine = 256, 4
    small = dome.reshape(128, 4, 512, 4, 3).mean((1, 3))
    y, x = (np.mgrid[: size * fine, : size * fine] + 0.5) / (size * fine) * 2 - 1
    square = x * x + y * y
    height = np.maximum((1 - square) / (1 + square), 0)
    row = np.arcsin(height) / (np.pi / 2) * 128 - 0.5
    column = (0.5 - np.arctan2(y, x) / (2 * np.pi)) * 512 - 0.5
    disc = np.stack([map_coordinates(np.pad(small[:, :, c], ((0, 0), (1, 1)), "wrap"), [row, column + 1], order=1, mode="nearest") for c in range(3)], 2)
    levels("dome", opaque(disc.reshape(size, fine, size, fine, 3).mean((1, 3))), np.sqrt)


if __name__ == "__main__":
    textures()
