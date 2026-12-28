"""What the materials of materials.ts and models.ts read on a PlayStation Vita: the CardputerZero's own textures and cars
in the formats of GXM, in `out/vita` of the port (tools/vita.sh).

    edrt-maps*.bin    textures by name, from the raw levels cook.py wrote
    edrt-cars.bin     cars and umbrellas, from rigid.bin of cars.py

    uv run --with numpy --with pillow python scenes/edinburgh/vita.py <port>
"""

import struct
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(sys.argv[1]).resolve()
VITA = ROOT / "out/vita"
OUT = Path(__file__).resolve().parents[2] / "out/edinburgh"
sys.path.insert(0, str(ROOT / "vita/cook"))
import bc1  # noqa: E402

# A file fits the 16 MiB the development container takes at once.
LIMIT = 16 * 1024 * 1024 - 65536


def write(name, data):
    (VITA / f"edrt-{name}.bin").write_bytes(data)
    print(f"edrt-{name}.bin {len(data) / 1e6:.2f} MB")


def blocks(image):
    h, w = image.shape
    return image.reshape(h // 4, 4, w // 4, 4).transpose(0, 2, 1, 3).reshape(-1, 16).astype("i4")


def bc4(image):
    """One channel, eight values between the ends of each block. Pulling the ends in
    a little helps where only one texel is at an end."""
    b = blocks(image)
    best, words = np.full(len(b), 1 << 30), np.zeros((len(b), 8), "u1")
    low, high = b.min(1), b.max(1)
    for a, c in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 2)):
        inset = (high - low) * 0.035
        lo, hi = np.rint(low + a * inset).astype("i4"), np.rint(high - c * inset).astype("i4")
        # Equal ends select the mode with 0 and 255; code 0 is right in both.
        steps = np.stack([hi, lo, *((((7 - k) * hi + k * lo + 3) // 7) for k in range(1, 7))], 1)
        far = np.abs(b[:, :, None] - steps[:, None, :])
        code = far.argmin(2)
        code[hi == lo] = 0
        error = (np.take_along_axis(far, code[:, :, None], 2)[:, :, 0] ** 2).sum(1)
        better = error < best
        best[better] = error[better]
        bits = (code.astype("u8") << (np.arange(16, dtype="u8") * np.uint64(3))).sum(1, dtype="u8")
        rows = np.concatenate([np.stack([hi, lo], 1).astype("u1"), bits[:, None].view("u1").reshape(-1, 8)[:, :6]], 1)
        words[better] = rows[better]
    return words


def encode(kind, rgba):
    h, w = rgba.shape[:2]
    if kind == "rgba8":
        return rgba.tobytes()
    if kind == "bc1":
        return bc1.encode(Image.fromarray(rgba[:, :, :3]))[128:]
    if kind == "bc4":
        return bc4(rgba[:, :, 0]).tobytes()
    if kind == "bc5":
        return np.concatenate([bc4(rgba[:, :, 0]), bc4(rgba[:, :, 1])], 1).tobytes()
    if kind == "565":
        r, g, b = (np.rint(rgba[:, :, k] / 255.0 * top).astype("<u2") for k, top in enumerate((31, 63, 31)))
        return (r | g << 5 | b << 11).astype("<u2").tobytes()
    raise ValueError(kind)


KINDS = ["rgba8", "bc1", "bc3", "bc4", "bc5", "565"]
STONES = ["blocks", "roof", "rubble", "plaster", "stone", "kirk"]
GROUND = ["road", "flags", "paving"]
# What wears each map: the material reads the first channel of `bc4`, the first
# and the last of `bc5`, and three of the others.
FORMATS = {
    **dict.fromkeys([*STONES, *GROUND, "fronts", "fabric", "dome"], "bc1"),
    **dict.fromkeys([f"{name}-n" for name in STONES], "bc5"),
    **dict.fromkeys([f"{name}-n" for name in GROUND], "565"),
    **dict.fromkeys(["basin", "metal"], "bc4"),
    "clouds": "rgba8",
}


def clothes():
    """The Vita's own maps of what people wear, four times the CardputerZero's
    texels: sRGB bytes, which the materials square."""
    data, at = (VITA / "edrt-cloth.bin").read_bytes(), 4
    for person in range(5):
        w, h, levels, kind, size = struct.unpack_from("<5I", data, at)
        # The first has metal in its alpha, which `metal` holds by itself.
        yield f"cloth{person}", ("bc1", "bc3")[kind - 1], w, h, levels, data[at + 20 : at + 20 + size]
        at += 20 + size


def maps():
    def one(item):
        name, kind = item
        data = (OUT / f"{name}.raw").read_bytes()
        w, h, levels = struct.unpack_from("<III", data)
        at, out, kept = 12, [], 0
        for l in range(levels):
            lw, lh = w >> l, h >> l
            rgba = np.frombuffer(data, "u1", lw * lh * 4, at).reshape(lh, lw, 4)
            at += lw * lh * 4
            # A block has four texels to a side.
            if kind.startswith("bc") and min(lw, lh) < 4:
                break
            out.append(encode(kind, rgba))
            kept += 1
        return name, kind, w, h, kept, b"".join(out)

    with ThreadPoolExecutor(6) as pool:
        made = [*pool.map(one, FORMATS.items()), *clothes()]
    files = [[]]
    for name, kind, w, h, levels, data in made:
        if sum(map(len, files[-1])) + len(data) > LIMIT:
            files.append([])
        files[-1].append(struct.pack("<16s5I", name.encode(), KINDS.index(kind), w, h, levels, len(data)) + data)
        print(f"  {name:10} {kind:6} {w} x {h}, {levels} levels, {len(data) / 1e6:.2f} MB")
    for old in VITA.glob("edrt-maps*.bin"):
        old.unlink()
    for k, rows in enumerate(files):
        write(f"maps{k}", struct.pack("<4sII", b"EMP2", len(files), len(rows)) + b"".join(rows))


if __name__ == "__main__":
    maps()
    write("cars", (OUT / "rigid.bin").read_bytes())
