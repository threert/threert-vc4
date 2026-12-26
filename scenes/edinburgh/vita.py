"""The EdinburghRT street for the PlayStation Vita, in the formats the materials of
materials.ts and models.ts read, which are the CardputerZero's as well.

The Vita keeps its own pieces, levels of detail and visibility, so every batch has
its vertices and indices in the order they had. The files it adds to `out/vita` of
the checkout:

    edrt-street.bin   the header of edrt-city.bin, with vertices of 20 bytes
    edrt-stones*.bin  the batches
    edrt-land.bin     the land under the paving, and the rooms behind windows
    edrt-maps*.bin    textures by name, from the raw levels cook.py wrote
    edrt-cars.bin     cars and umbrellas, from rigid.bin of cars.py

    uv run --with numpy --with scipy --with pillow --with meshoptimizer --with resvg-py \\
        python scenes/edinburgh/vita.py <EdinburghRT checkout> [scene] [maps]
"""

import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cook
import numpy as np
from cook import BATCH, MATERIALS, OUT, ROOT, VITA, asset
from PIL import Image

sys.path.insert(0, str(ROOT / "vita/cook"))
import bc1  # noqa: E402

# A file fits the 16 MiB the development container takes at once.
LIMIT = 16 * 1024 * 1024 - 65536
LAND = np.array([0.0, 320.0, 86.0])
STRIDE = 20


def job(args):
    return cook.convert(*args)


def scene():
    city = bytearray(asset("city"))
    n, parts = struct.unpack_from("<II", city, 4)
    batches = np.frombuffer(city, BATCH, n, 12)
    mesh = [asset(f"mesh{i}") for i in range(parts)]
    tree, colours, strengths, _ = cook.emitters()
    jobs = []
    for b in batches:
        at, m = int(b["offset"]), int(b["material"])
        end = at + int(b["vertices"]) * 16
        raw = np.frombuffer(mesh[b["part"]], "u1", end - at, at).reshape(-1, 16)
        faces = np.frombuffer(mesh[b["part"]], "<u2", int(b["counts"][0]) * 3, end).reshape(-1, 3).astype("i8")
        glow = None
        if m in (0, 7, 8):
            p = raw[:, :6].copy().view("<i2") * float(b["unit"]) + b["origin"]
            distance, near = tree.query(p[faces].mean(1), workers=-1)
            hit = distance < 0.004
            colour, strength = np.ones((len(p), 3)), np.zeros(len(p))
            for k in range(3):
                colour[faces[hit, k]] = colours[near[hit]]
                strength[faces[hit, k]] = strengths[near[hit]]
            glow = (colour, strength)
        jobs.append((raw, faces, float(b["unit"]), b["origin"].astype("f8"), m, glow))
    # The land under the paving wears the map `bed`; rooms are plain.
    ground, at, surfaces = asset("ground"), 4, []
    for material in (12, 0):
        v, i = struct.unpack_from("<II", ground, at)
        faces = np.frombuffer(ground, "<u2", i, at + 8 + v * 16).reshape(-1, 3).astype("i8")
        jobs.append((np.frombuffer(ground, "u1", v * 16, at + 8).reshape(-1, 16), faces, 1 / 128, LAND, material, None))
        surfaces.append(faces)
        at += 8 + v * 16 + i * 2
    start = time.time()
    with ProcessPoolExecutor() as pool:
        made = list(pool.map(job, jobs, chunksize=16))
    print(f"{sum(map(len, made))} vertices in {time.time() - start:.0f} s")
    land, rooms = made[n:]
    land[:, :6] = cook.settle(land[:, :6].copy().view("<i2") / 128 + LAND)
    # The light of the paving under puddles. It writes into the rows.
    rows = [[r, j[1], j[2], j[4]] for r, j in zip(made[:n], jobs)]
    cook.drain(rows, [tuple(b["origin"]) for b in batches])

    files, table = [bytearray()], np.frombuffer(city, BATCH, n, 12)
    for b, row, source in zip(table, rows, jobs):
        faces = source[1].astype("<u2").tobytes()
        size = len(row[0]) * STRIDE + len(faces)
        if len(files[-1]) + size + 16 > LIMIT:
            files.append(bytearray())
        out = files[-1]
        out += bytes(-len(out) % 16)
        b["part"], b["offset"] = len(files) - 1, len(out)
        out += row[0].tobytes() + faces
    city[:12] = struct.pack("<4sII", b"ECT3", n, len(files))
    write("street", city)
    for k, data in enumerate(files):
        write(f"stones{k}", data)
    out = bytearray(b"EGR3")
    for row, faces in zip((land, rooms), surfaces):
        out += struct.pack("<II", len(row), faces.size) + row.tobytes() + faces.astype("<u2").tobytes()
    write("land", out)
    write("cars", (OUT / "rigid.bin").read_bytes())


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
    **dict.fromkeys([*STONES, *GROUND, "bed", "fronts", "fabric", "dome"], "bc1"),
    **dict.fromkeys([f"{name}-n" for name in STONES], "bc5"),
    **dict.fromkeys([f"{name}-n" for name in GROUND], "565"),
    **dict.fromkeys(["basin", "metal"], "bc4"),
    "clouds": "rgba8",
}


def clothes():
    """The Vita's own maps of what people wear, four times the CardputerZero's
    texels: sRGB bytes, which the materials square."""
    data, at = asset("cloth"), 4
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
    for k, rows in enumerate(files):
        write(f"maps{k}", struct.pack("<4sII", b"EMP2", len(files), len(rows)) + b"".join(rows))


if __name__ == "__main__":
    wanted = sys.argv[2:] or ["scene", "maps"]
    if "maps" in wanted:
        maps()
    if "scene" in wanted:
        scene()
assert MATERIALS[0] == "white"
