"""The EdinburghRT street for the CardputerZero.

Reads the survey that EdinburghRT's Vita cook made (`out/vita` of that
checkout: batches, detail levels, visibility lists and light transport) and
writes `out/edinburgh/scene.bin`, plus each texture's levels as raw RGBA for
`vc4rt etc1`. Light goes back from the Vita's display curve to linear values,
stored as square roots. Vertices gain a normal and an emission.

    uv run --with numpy --with scipy --with pillow python cook.py <EdinburghRT checkout>
"""

import json
import struct
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

ROOT = Path(sys.argv[1]).resolve()
VITA = ROOT / "out/vita"
SRC = ROOT / "walk/scene"
OUT = Path(__file__).resolve().parents[2] / "out/edinburgh"
OUT.mkdir(parents=True, exist_ok=True)
MATERIALS = ["white", "blocks", "roof", "rubble", "plaster", "stone", "kirk", "fronts", "fabric", "road", "flags", "paving", "water"]
# Full scale of the 8-bit lamp irradiance and of the emission.
LAMP = 16.0
GLOW = 8.0


def asset(name):
    return (VITA / f"edrt-{name}.bin").read_bytes()


BATCH = np.dtype([("center", "<f4", 3), ("half", "<f4", 3), ("origin", "<f4", 3), ("unit", "<f4"), ("material", "<u4"), ("part", "<u4"), ("offset", "<u4"), ("vertices", "<u4"), ("counts", "<u2", 16)])
LIST = np.dtype([("batch", "<u2"), ("part", "<u2"), ("offset", "<u4"), ("counts", "<u2", 16)])


def display_curve(plain):
    """From the Vita's 8-bit vertex colour back to linear reflected light."""
    x = np.concatenate([[0], np.geomspace(1e-5, 40, 6000)])
    y = np.clip(1.38 * x**0.59 / (1 + 0.69 * x**0.65), 0, 1) * (1 if plain else 1.44)
    return np.interp(np.arange(256) / 255, y, x).astype("f4")


def lamp_curve():
    """The signed lamp byte to a signed square root of irradiance."""
    s = (np.arange(256) - 128) / 78
    e = -np.log(1 - np.minimum(np.abs(s), 0.985) ** (1 / 0.77)) / 0.161
    root = np.sqrt(np.minimum(e / LAMP, 1))
    return np.rint(128 + np.sign(s) * root * 127).clip(0, 255).astype("u1")


def flux_curve():
    return np.rint(np.sqrt((np.arange(256) / 255) ** (1 / 0.71)) * 255).astype("u1")


CURVES = [np.rint(np.sqrt(np.minimum(display_curve(plain), 1)) * 255).astype("u1") for plain in (False, True)]
LAMPS, FLUX = lamp_curve(), flux_curve()


def emitters():
    """Triangle centres, colours and strengths of lamps, panes and lit rooms."""
    info = json.loads((VITA / "cook/street.json").read_text())
    data = np.memmap(VITA / "cook/street.bin", "<f4", "r")
    at, centres, colours, glow, tags = 0, [], [], [], []
    for g in info["groups"]:
        n = g["n"]
        if g["tag"] in ("lamp", "pane", "fabric", "fronts"):
            p = data[at : at + n * 3].reshape(-1, 3, 3)
            c = data[at + n * 6 : at + n * 9].reshape(-1, 3, 3).mean(1) * np.array(g.get("tint") or [1, 1, 1])
            centres.append(p.mean(1))
            colours.append(c)
            glow.append(np.full(n // 3, g["emission"], "f4"))
            tags.append(np.full(n // 3, ("lamp", "pane", "fabric", "fronts").index(g["tag"])))
        at += n * 11
    return cKDTree(np.concatenate(centres)), np.concatenate(colours), np.concatenate(glow), np.concatenate(tags)


def octahedral(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9)
    xy = n[:, :2]
    fold = (1 - np.abs(xy[:, ::-1])) * np.where(xy >= 0, 1, -1)
    return np.where(n[:, 2:] < 0, fold, xy)


def frames(p, uv, faces):
    """Area-weighted normals, and on which side of the canonical tangent u grows."""
    e1, e2 = p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]]
    d1, d2 = uv[faces[:, 1]] - uv[faces[:, 0]], uv[faces[:, 2]] - uv[faces[:, 0]]
    cross = np.cross(e1, e2)
    normal = np.zeros_like(p)
    for k in range(3):
        np.add.at(normal, faces[:, k], cross)
    length = np.linalg.norm(normal, axis=1, keepdims=True)
    normal = np.where(length > 1e-12, normal / np.maximum(length, 1e-12), [0, 0, 1])
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    tangent = (e1 * d2[:, 1:] - e2 * d1[:, 1:]) * np.sign(det)[:, None]
    bitangent = (e2 * d1[:, :1] - e1 * d2[:, :1]) * np.sign(det)[:, None]
    t, b = np.zeros_like(p), np.zeros_like(p)
    for k in range(3):
        np.add.at(t, faces[:, k], tangent)
        np.add.at(b, faces[:, k], bitangent)
    return normal, t, b


# How far v runs against "up" on walls and against y on floors, by area.
DIRECTION = np.zeros((len(MATERIALS), 2, 2))


def convert(raw, faces, unit, material, glow=None):
    """16-byte Vita vertices to the 20-byte format of `layout.ts`."""
    raw = raw.reshape(-1, 16)
    pos = raw[:, :6].copy().view("<i2")
    p = pos.astype("f8") * unit
    uv = raw[:, 8:12].copy().view("<f2").astype("f8")
    normal, t, b = frames(p, uv, faces)
    # The street shows both sides of a face; the outside of a house is lit.
    wall = np.abs(normal[:, 2]) < 0.7
    canonical = np.where(wall[:, None], np.stack([-normal[:, 1], normal[:, 0], np.zeros(len(p))], 1), [1.0, 0, 0])
    side = (t * canonical).sum(1) < 0
    along = np.where(wall, b[:, 2], b[:, 1])
    for w in (0, 1):
        DIRECTION[material, w] += [along[(wall == w) & (along > 0)].sum(), -along[(wall == w) & (along < 0)].sum()]
    out = np.zeros((len(p), 20), "u1")
    out[:, :6] = raw[:, :6]
    out[:, 6:8] = np.rint(octahedral(normal) * 127.5 + 127.5).clip(0, 255)
    out[:, 8:12] = raw[:, 8:12]
    out[:, 12:15] = CURVES[material == 0][raw[:, 12:15]]
    out[:, 15] = LAMPS[raw[:, 15]]
    out[:, 16:18] = FLUX[raw[:, 6:8]]
    out[:, 18] = np.where(side, 255, 0)
    if glow is not None:
        colour, strength = glow
        lit = strength > 0
        out[lit, 12:15] = np.rint(np.sqrt(colour[lit].clip(0, 1)) * 255)
        out[lit, 19] = np.rint(np.sqrt((strength[lit] / GLOW).clip(0, 1)) * 255)
    return out


def scene():
    city = asset("city")
    n, parts = struct.unpack_from("<II", city, 4)
    batches = np.frombuffer(city, BATCH, n, 12)
    at = 12 + n * BATCH.itemsize
    w, h = struct.unpack_from("<II", city, at)
    grid = np.frombuffer(city, "<f4", 3, at + 8)
    heights = np.frombuffer(city, "<f4", w * h, at + 20)
    views = asset("views")
    count, _, cells = struct.unpack_from("<III", views, 4)
    lists = np.frombuffer(views, LIST, count, 16)
    at = 16 + count * LIST.itemsize
    sectors = []
    for _ in range(cells):
        size = struct.unpack_from("<H", views, at)[0]
        sectors.append(np.frombuffer(views, "<u2", size * 2, at + 2).reshape(-1, 2))
        at += 2 + size * 4
    used = np.unique(np.concatenate([lists["batch"][s[:, 0]] for s in sectors]))
    print(f"{len(used)} of {n} batches can be seen from the street")

    mesh = [np.frombuffer(asset(f"mesh{i}"), "u1") for i in range(parts)]
    index = np.frombuffer(asset("index0"), "u1")
    tree, colours, strengths, tags = emitters()
    vertices, rows, offset = [], [], 0
    renumber = np.full(n, 0xFFFF, "<u2")
    for new, i in enumerate(used):
        b = batches[i]
        renumber[i] = new
        start = int(b["offset"])
        end = start + int(b["vertices"]) * 16
        data = mesh[b["part"]]
        faces = data[end : end + int(b["counts"][0]) * 6].copy().view("<u2").reshape(-1, 3)
        glow = None
        if b["material"] in (0, 7, 8):
            p = data[start:end].reshape(-1, 16)[:, :6].copy().view("<i2") * float(b["unit"]) + b["origin"]
            distance, near = tree.query(p[faces].mean(1))
            hit = distance < 0.004
            colour, strength = np.ones((len(p), 3)), np.zeros(len(p))
            for k in range(3):
                colour[faces[hit, k]] = colours[near[hit]]
                strength[faces[hit, k]] = strengths[near[hit]]
            glow = (colour, strength)
        out = convert(data[start:end], faces, float(b["unit"]), int(b["material"]), glow)
        vertices.append(out)
        rows.append(struct.pack("<10f3I", *b["center"], *b["half"], *b["origin"], b["unit"], b["material"], offset, len(out)))
        offset += len(out) * 20
    vertices = np.concatenate(vertices)
    table = [struct.pack("<II", int(renumber[row["batch"]]), int(row["offset"])) + row["counts"].tobytes() for row in lists]
    starts = np.cumsum([0] + [len(s) for s in sectors]).astype("<u4")
    entries = np.concatenate(sectors).astype("<u2")

    ground = asset("ground")
    surfaces, at = [], 4
    for material in (11, 0):
        v, i = struct.unpack_from("<II", ground, at)
        faces = np.frombuffer(ground, "<u2", i, at + 8 + v * 16)
        out = convert(np.frombuffer(ground, "u1", v * 16, at + 8), faces.reshape(-1, 3), 1 / 128, material)
        surfaces.append((out.tobytes(), faces.tobytes()))
        at += 8 + v * 16 + i * 2
    light = asset("light")
    lamps = np.frombuffer(light, "<f4", 16 * 5, 28)

    sections = {
        "batches": b"".join(rows), "lists": b"".join(table), "cells": struct.pack("<II3f", w, h, *grid) + heights.tobytes() + starts.tobytes(),
        "entries": entries.tobytes(), "lamps": lamps.tobytes(),
        "bed.v": surfaces[0][0], "bed.i": surfaces[0][1], "inside.v": surfaces[1][0], "inside.i": surfaces[1][1],
        "index": index.tobytes(), "vertices": vertices.tobytes(),
    }
    with open(OUT / "scene.bin", "wb") as file:
        file.write(struct.pack("<4sI", b"EDZ1", len(sections)))
        for name, data in sections.items():
            pad = -(file.tell() + 16 + 8) % 16
            file.write(struct.pack("<16sII", name.encode(), len(data), pad) + bytes(pad) + data)
            print(f"  {name:9} {len(data) / 1e6:7.2f} MB")
    print("v by material (floor +y/-y, wall +z/-z):")
    for name, d in zip(MATERIALS, DIRECTION):
        print(f"  {name:8}", np.round(d / max(d.sum(), 1e-9), 2).tolist())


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


def bed():
    """The street from above, as the Vita cook baked it, at 2048 x 2048."""
    data = asset("ground")
    at = 4
    for _ in range(2):
        v, i = struct.unpack_from("<II", data, at)
        at += 8 + v * 16 + i * 2
    w, h = struct.unpack_from("<II", data, at)
    blocks = np.frombuffer(data, np.dtype([("c", "<u2", 2), ("bits", "<u4")]), w * h // 16, at + 20)
    c = blocks["c"].astype("i4")
    ends = np.stack([(c >> 11) * 255 / 31, (c >> 5 & 63) * 255 / 63, (c & 31) * 255 / 31], -1)
    a, b = ends[:, 0], ends[:, 1]
    four = (c[:, 0] > c[:, 1])[:, None]
    palette = np.stack([a, b, np.where(four, (2 * a + b) / 3, (a + b) / 2), np.where(four, (a + 2 * b) / 3, 0)], 1)
    code = blocks["bits"][:, None] >> (np.arange(16, dtype="u4") * 2) & 3
    texels = np.take_along_axis(palette, code[:, :, None].astype("i8"), 1).reshape(h // 4, w // 4, 4, 4, 3)
    image = texels.transpose(0, 2, 1, 3, 4).reshape(h, w, 3)
    image = 0.5 * (image[:, ::2] + image[:, 1::2])
    # Vertex colour times a texture of mean 170, both on the display curve.
    linear = np.interp(image / 170, np.arange(256) / 255, display_curve(False))
    print("bed", w, h, linear.mean((0, 1)), linear.max())
    levels("bed", opaque(linear.clip(0, 1)), lambda x: np.sqrt(np.maximum(x, 0)))


def textures():
    root = lambda x: np.sqrt(np.maximum(x, 0))
    for tag in ("blocks", "roof", "rubble", "plaster", "stone", "kirk", "road", "flags", "paving"):
        colour = srgb(load(tag, 1024))
        # Grey detail around a mean of one half: the vertices carry the hue.
        # The material multiplies by two.
        mean = colour.mean()
        levels(tag, opaque(colour * (0.5 / mean)), lambda x: root(x) if x.shape[2] == 4 else x)
        ground = tag in ("road", "flags", "paving")
        n = load(f"{tag}-n", 1024 if ground else 512) * 2 - 1
        rough = load(f"{tag}-r", 1024, "L") if ground else np.zeros(n.shape[:2])
        # x and y of the normal, and the roughness for the ground.
        levels(f"{tag}-n", np.dstack([n[:, :, 0] * 0.5 + 0.5, n[:, :, 1] * 0.5 + 0.5, rough, np.ones(n.shape[:2])]).astype("f4"), lambda x: x)
    fronts = srgb(np.asarray(Image.open(SRC / "fronts.jpg").convert("RGB"), "f4") / 255)
    levels("fronts", opaque(fronts), root)
    w, h = json.loads((VITA / "cook/street.json").read_text())["cloth"]
    cloth = np.fromfile(VITA / "cook/fabric.rgba", "u1").reshape(h, w, 4)[:, :, :3]
    print("cloth", w, h, cloth.mean((0, 1)))
    cloth = Image.fromarray(cloth).resize((512, 512), Image.Resampling.BILINEAR)
    levels("fabric", opaque(srgb(np.asarray(cloth, "f4") / 255)), root)
    basins()
    bed()
    sky()


def sky():
    clouds = np.fromfile(SRC / "clouds.bin", "<f2").reshape(1024, 2048, 4)[:, :, :3].astype("f4")
    print("clouds", clouds.min(), clouds.mean((0, 1)), clouds.max())
    # Above the horizon. Brightness beyond 4 belongs to the sun, which the sky
    # material draws.
    levels("clouds", opaque(np.minimum(clouds[512:], 4) / 4), np.sqrt, 1)


if __name__ == "__main__":
    if "ground" in sys.argv[2:]:
        basins()
        bed()
        sky()
        sys.exit()
    if "textures" not in sys.argv[2:]:
        scene()
    if "scene" not in sys.argv[2:]:
        textures()
