"""The maps of the traveller and the crowd for the CardputerZero: reads the
compressed ones EdinburghRT's Vita cook made (`edrt-cloth.bin`) and writes raw
levels for `vc4rt tex`.

    uv run --with numpy python scenes/edinburgh/cloth.py <EdinburghRT checkout>
"""

import struct
import sys
from pathlib import Path

import numpy as np

SOURCE = Path(sys.argv[1]).resolve() / "out/vita/edrt-cloth.bin"
OUT = Path(__file__).resolve().parents[2] / "out/edinburgh"
SIZE = 1024


def unpack(blocks, w, h, alpha):
    """BC1, or BC3 with its alpha, to h x w x 4 bytes."""
    kind = [("a", "u1", 2), ("abits", "u1", 6)] * alpha + [("c", "<u2", 2), ("bits", "<u4")]
    rows = np.frombuffer(blocks, np.dtype(kind), w * h // 16)
    c = rows["c"].astype("i4")
    ends = np.stack([(c >> 11) * 255 / 31, (c >> 5 & 63) * 255 / 63, (c & 31) * 255 / 31], -1)
    a, b = ends[:, 0], ends[:, 1]
    four = (c[:, 0] > c[:, 1])[:, None] | alpha
    palette = np.stack([a, b, np.where(four, (2 * a + b) / 3, (a + b) / 2), np.where(four, (a + 2 * b) / 3, 0)], 1)
    code = rows["bits"][:, None] >> (np.arange(16, dtype="u4") * 2) & 3
    texels = np.full((len(rows), 16, 4), 255.0, "f4")
    texels[:, :, :3] = np.take_along_axis(palette, code[:, :, None].astype("i8"), 1)
    if alpha:
        a0, a1 = (rows["a"][:, k].astype("f4") for k in (0, 1))
        steps = [a0, a1]
        eight = a0 > a1
        for k in range(1, 7):
            five = ((5 - k) * a0 + k * a1) / 5 if k < 5 else np.full(len(a0), 0.0 if k == 5 else 255.0)
            steps.append(np.where(eight, ((7 - k) * a0 + k * a1) / 7, five))
        bits = np.zeros(len(rows), "u8")
        for k in range(6):
            bits |= rows["abits"][:, k].astype("u8") << np.uint64(8 * k)
        code = bits[:, None] >> (np.arange(16, dtype="u8") * np.uint64(3)) & np.uint64(7)
        texels[:, :, 3] = np.take_along_axis(np.stack(steps, 1), code.astype("i8"), 1)
    return texels.reshape(h // 4, w // 4, 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(h, w, 4)


def write(name, image, stop):
    """`image` holds sRGB bytes; the materials square what they read."""
    n = int(np.log2(len(image))) - stop
    with open(OUT / f"{name}.raw", "wb") as file:
        file.write(struct.pack("<III", len(image), len(image), n))
        for _ in range(n):
            file.write(np.rint(image).clip(0, 255).astype("u1").tobytes())
            image = 0.25 * (image[::2, ::2] + image[1::2, ::2] + image[::2, 1::2] + image[1::2, 1::2])


data = SOURCE.read_bytes()
assert data[:4] == b"EAT1"
at = 4
for person in range(5):
    w, h, levels, kind, size = struct.unpack_from("<5I", data, at)
    at += 20
    first, alpha = at, kind == 2
    while w > SIZE:
        first += w * h if alpha else w * h // 2
        w, h = w // 2, h // 2
    image = unpack(data[first : first + w * h // (1 if alpha else 2)], w, h, alpha)
    # Charts of the atlas do not survive more than four halvings.
    write(f"cloth{person}", image, 6)
    if alpha:
        metal = np.repeat(image[:, :, 3:], 4, 2)
        write("metal", 0.25 * (metal[::2, ::2] + metal[1::2, ::2] + metal[::2, 1::2] + metal[1::2, 1::2]), 5)
    print(person, w, h, image.mean((0, 1)))
    at += size
