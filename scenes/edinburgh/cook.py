"""The EdinburghRT street for the CardputerZero.

Reads the survey that EdinburghRT's Vita cook made (`out/vita` of that
checkout: batches and light transport) and writes `out/edinburgh/pieces.bin`,
from which `sight` makes `city.bin`, plus each texture's levels as raw RGBA for
`vc4rt etc1`. Light goes back from the Vita's display curve to linear values,
stored as square roots. Vertices gain the direction of the lamps' light and an
emission.

    uv run --with numpy --with scipy --with pillow --with meshoptimizer python cook.py <EdinburghRT checkout>
"""

import json
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, minimum_filter
from scipy.spatial import cKDTree

import lods
from lods import ERRORS

ROOT = Path(sys.argv[1]).resolve()
VITA = ROOT / "out/vita"
SRC = ROOT / "walk/scene"
OUT = Path(__file__).resolve().parents[2] / "out/edinburgh"
OUT.mkdir(parents=True, exist_ok=True)
MATERIALS = ["white", "blocks", "roof", "rubble", "plaster", "stone", "kirk", "fronts", "fabric", "road", "flags", "paving", "water"]
# Full scale of the 8-bit lamp irradiance and of the emission.
LAMP = 16.0
GLOW = 8.0
# Pieces of a batch are about this wide, in metres.
PIECE = 8.0


def asset(name):
    return (VITA / f"edrt-{name}.bin").read_bytes()


BATCH = np.dtype([("center", "<f4", 3), ("half", "<f4", 3), ("origin", "<f4", 3), ("unit", "<f4"), ("material", "<u4"), ("part", "<u4"), ("offset", "<u4"), ("vertices", "<u4"), ("counts", "<u2", 16)])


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
# x, y, z, range and candela; the first ones hang in the arcade.
STREET_LAMPS = np.frombuffer(asset("light"), "<f4", 16 * 5, 28).reshape(16, 5).astype("f8")
ARCADE = 3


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


def lamp_vectors(p, normal, material, arcade):
    """Direction to the lamps that shine on each vertex, in the frame of its
    texture: a flat normal gives the baked irradiance back, so the vector is
    divided by its own cosine."""
    n = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
    total = n * 1e-4
    for k, (*at, _, candela) in enumerate(STREET_LAMPS):
        d = np.array(at) - p
        w = candela / (0.05 + (d * d).sum(1)) ** 1.5 * ((d * n).sum(1) > 0) * (arcade == (k < ARCADE))
        total = total + d * w[:, None]
    total /= np.linalg.norm(total, axis=1, keepdims=True)
    wall = np.abs(n[:, 2]) < 0.7
    along = np.where(wall[:, None], np.stack([-n[:, 1], n[:, 0], np.zeros(len(n))], 1), [1.0, 0, 0])
    along /= np.linalg.norm(along, axis=1, keepdims=True)
    local = np.stack([(total * along).sum(1), (total * lods.cross(n, along)).sum(1), (total * n).sum(1)], 1)
    return local / np.maximum(local[:, 2:], 0.3)


def convert(raw, faces, unit, origin, material, glow=None):
    """16-byte Vita vertices to the 20-byte format of `street` in materials.ts."""
    raw = raw.reshape(-1, 16)
    p = raw[:, :6].copy().view("<i2").astype("f8") * unit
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
    out[:, 12:15] = CURVES[material == 0][raw[:, 12:15]]
    out[:, 15] = LAMPS[raw[:, 15]]
    out[:, 16:18] = FLUX[raw[:, 6:8]]
    v = lamp_vectors(p + origin, normal, material, raw[:, 15] < 128)
    if material in (0, 7, 8):
        # No normal map: the cosine goes into the irradiance.
        share = np.sqrt(v[:, 2].clip(0, 1))
        out[:, 15] = np.rint(128 + (out[:, 15] - 128.0) * share)
    elif material >= 9:
        # The ground's texture runs along +x on every slab, turned over where
        # it ran the other way. Water and land take theirs from the position.
        if material < 12:
            uv[side, 0] *= -1
    else:
        v[side, 0] *= -1
    if material not in (0, 7, 8):
        out[:, 6:8] = np.rint(127.5 + v[:, :2] / 3.4 * 127.5).clip(0, 255)
        out[:, 18] = np.rint(v[:, 2].clip(0, 1) * 255)
    if material >= 9:
        # Sides of slabs mirror nothing.
        up = np.abs(normal[:, 2]) / np.maximum(np.linalg.norm(normal, axis=1), 1e-9)
        x = ((up - 0.77) / 0.195).clip(0, 1)
        out[:, 19] = np.rint(x * x * (3 - 2 * x) * 255)
    out[:, 8:12] = uv.astype("<f2").view("u1").reshape(-1, 4)
    if glow is not None:
        colour, strength = glow
        lit = strength > 0
        out[lit, 12:15] = np.rint(np.sqrt(colour[lit].clip(0, 1)) * 255)
        out[lit, 19] = np.rint(np.sqrt((strength[lit] / GLOW).clip(0, 1)) * 255)
    return out


def street():
    """The survey itself: corners, colours and texture coordinates of every
    triangle, and its material."""
    info = json.loads((VITA / "cook/street.json").read_text())
    data = np.memmap(VITA / "cook/street.bin", "<f4", "r")
    at, columns = 0, ([], [], [], [])
    for part in info["groups"]:
        n, name = part["n"], part["tag"]
        position, _, colour, uv = (data[at + n * a : at + n * b].reshape(-1, 3, b - a) for a, b in ((0, 3), (3, 6), (6, 9), (9, 11)))
        at += n * 11
        material = MATERIALS.index(name) if name in MATERIALS else 0
        for column, value in zip(columns, (position, colour * np.array(part.get("tint", [1, 1, 1]), "f4"), uv, np.full(n // 3, material))):
            column.append(value)
    return [np.concatenate(c) for c in columns]


def complete(batches, mesh):
    """Vertices and faces of every batch. The Vita cook leaves out triangles
    smaller than ten square centimetres where its survey did not meet them:
    letters, twigs and tracery lose parts. They come back here, each to the batch
    of the nearest triangle of its material, whose light it takes."""
    made, middles, owners = [], [], []
    for n, b in enumerate(batches):
        start = int(b["offset"])
        end = start + int(b["vertices"]) * 16
        raw = mesh[b["part"]][start:end].reshape(-1, 16)
        faces = mesh[b["part"]][end : end + int(b["counts"][0]) * 6].copy().view("<u2").reshape(-1, 3).astype("i8")
        made.append((raw, faces))
        middles.append((raw[:, :6].copy().view("<i2") * float(b["unit"]) + b["origin"])[faces].mean(1))
        owners.append(np.stack([np.full(len(faces), n), np.arange(len(faces))], 1))
    middles, owners = np.concatenate(middles), np.concatenate(owners)
    position, colour, uv, material = street()
    centre = position.mean(1)
    normal = lods.cross(position[:, 1] - position[:, 0], position[:, 2] - position[:, 0])
    size = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(size, 1e-12)[:, None]
    far, _ = cKDTree(middles).query(centre, distance_upper_bound=0.01, workers=-1)
    # The survey's own district, where the camera can go.
    near = (np.abs(centre[:, 0]) < 82) & (np.abs(centre[:, 1] - 326) < 54)
    lost = (far > 0.0012) & near & (size > 2e-7)
    # What the kept ones are in the survey, for their colour before any light.
    _, source = cKDTree(centre).query(middles, workers=-1)
    extra = [[] for _ in made]
    for m in range(len(MATERIALS)):
        want, have = np.flatnonzero(lost & (material == m)), np.flatnonzero(batches["material"][owners[:, 0]] == m)
        if not len(want):
            continue
        # Turned by a right angle counts as a third of a metre away.
        key = lambda c, n: np.hstack([c, n * 0.24])
        found = cKDTree(key(middles[have], normal[source[have]])).query(key(centre[want], normal[want]), workers=-1)[1]
        light = have[found]
        for n, some in enumerate_groups(owners[light, 0]):
            extra[n].append((want[some], light[some]))
    count = 0
    for n, (b, (raw, faces)) in enumerate(zip(batches, made)):
        if not extra[n]:
            continue
        mine, light = (np.concatenate(c) for c in zip(*extra[n]))
        m = int(b["material"])
        rows = np.zeros((len(mine), 3, 16), "u1")
        rows[:, :, :6] = np.rint((position[mine] - b["origin"]) / float(b["unit"])).clip(-32767, 32767).astype("<i2").view("u1").reshape(-1, 3, 6)
        if m:
            t = uv[mine] * (1 if m == 8 else np.array([1, -1]))
            t = t - np.rint((t.min(1, keepdims=True) + t.max(1, keepdims=True)) * 0.5)
            rows[:, :, 8:12] = t.astype("<f2").view("u1").reshape(-1, 3, 4)
        # Its colour, times the light on the other one over that one's colour.
        shown = raw[faces[owners[light, 1]]]
        curve = display_curve(m == 0)
        lit = curve[shown[:, :, 12:15]].mean(1) / np.maximum(colour[source[light]].mean(1), 0.004)
        linear = colour[mine] * lit[:, None].clip(0, 4)
        rows[:, :, 12:15] = np.rint(np.interp(linear, curve, np.arange(256))).clip(0, 255)
        for k in (6, 7, 15):
            rows[:, :, k] = np.rint(shown[:, :, k].astype("f4").mean(1))[:, None]
        rows, index = np.unique(rows.reshape(-1, 16), axis=0, return_inverse=True)
        made[n] = np.concatenate([raw, rows]), np.concatenate([faces, index.reshape(-1, 3) + len(raw)])
        count += len(mine)
    print(count, "small triangles back")
    return made


def enumerate_groups(key):
    """Each value of `key` and where it is."""
    order = np.argsort(key, kind="stable")
    values, start = np.unique(key[order], return_index=True)
    return zip(values.tolist(), np.split(order, start[1:]))


def whole(jobs, places):
    """The Vita's batches cut through limbs, mouldings and stones, and what is left
    of one has nothing to simplify. Every connected part no larger than a piece
    goes to the batch that has most of it. Marks the limbs of trees."""
    unit, moved = 0.001, 0
    for m in range(len(MATERIALS)):
        mine = [n for n, job in enumerate(jobs) if job[3] == m and abs(job[2] - unit) < 1e-6]
        if not mine:
            continue
        origin = np.rint(np.array([places[n][:3] for n in mine]) / unit).astype("i8")
        start = np.cumsum([0] + [len(jobs[n][0]) for n in mine])
        rows = np.concatenate([jobs[n][0] for n in mine])
        faces = np.concatenate([jobs[n][1] + at for n, at in zip(mine, start)])
        batch = np.repeat(np.arange(len(mine)), [len(jobs[n][1]) for n in mine])
        p = rows[:, :6].copy().view("<i2") + np.repeat(origin, np.diff(start), 0)
        q = p - p.min(0)
        part = lods.parts(np.unique(q[:, 0] | q[:, 1] << 20 | q[:, 2] << 40, return_inverse=True)[1].reshape(-1)[faces])
        count = part.max() + 1
        low, high = np.full((count, 3), 1 << 40), np.full((count, 3), -(1 << 40))
        for k in range(3):
            np.minimum.at(low, part, p[faces[:, k]])
            np.maximum.at(high, part, p[faces[:, k]])
        both, faces_in = np.unique(part * len(mine) + batch, return_counts=True)
        order = np.lexsort((faces_in, both // len(mine)))
        last = np.flatnonzero(np.diff(both[order] // len(mine), append=-1))
        most = both[order][last] % len(mine)
        small = ((high - low).max(1) * unit <= PIECE) & (np.maximum(np.abs(low - origin[most]), np.abs(high - origin[most])).max(1) < 32767)
        target = np.where(small[part], most[part], batch)
        moved += (target != batch).sum()
        thick = lods.limbs(p * unit, faces, part) if m == 0 else np.zeros(len(faces))
        for k, n in enumerate(mine):
            here = np.flatnonzero(target == k)
            used, index = np.unique(faces[here], return_inverse=True)
            own = rows[used]
            own[:, :6] = (p[used] - origin[k]).astype("<i2").view("u1").reshape(-1, 6)
            jobs[n] = (own, index.reshape(-1, 3), *jobs[n][2:6], thick[here])
    print(moved, "triangles to where the rest of their part is")


def hidden(jobs, places):
    """Leaves out what no camera sees, by `seen.bin` of `sight seen=1`: the backs of
    stones, for example. What goes on where a face shows stays."""
    if not (OUT / "seen.bin").exists():
        return print("no seen.bin: every triangle stays")
    key = lambda rows: np.ascontiguousarray(rows.astype("<i4")).view(np.dtype((np.void, 16))).ravel()
    seen = np.unique(key(np.fromfile(OUT / "seen.bin", "<i4").reshape(-1, 4)))
    count = [0, 0]
    for n, (rows, faces, unit, material, size, loose, limb) in enumerate(jobs):
        if material >= 12 or not len(faces):
            continue
        p = rows[:, :6].copy().view("<i2") * unit + np.array(places[n][:3])
        normal = lods.cross(p[faces[:, 1]] - p[faces[:, 0]], p[faces[:, 2]] - p[faces[:, 0]])
        mine = key(np.c_[np.rint(p * 1000).astype("i8")[faces].sum(1), (normal > 0) @ [1, 2, 4]])
        shows = seen[np.searchsorted(seen, mine).clip(0, len(seen) - 1)] == mine
        normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-12)[:, None]
        weld = np.unique(rows[:, :6].copy().view("<i2"), axis=0, return_inverse=True)[1].reshape(-1)[faces]
        around = np.stack([np.bincount(weld[shows].ravel(), np.repeat(normal[shows, k], 3), weld.max() + 1) for k in range(3)], 1).astype("f8")
        around /= np.maximum(np.linalg.norm(around, axis=1), 1e-12)[:, None]
        stays = shows | ((around[weld] * normal[:, None]).sum(2).max(1) > 0.3)
        count[0] += stays.sum()
        count[1] += len(stays)
        jobs[n] = (rows, faces[stays], unit, material, size, loose, None if limb is None else limb[stays])
    print(f"{count[0]} of {count[1]} triangles show or go on where one shows")


def drain(jobs, places):
    """Puddles lie on the stones as a film of their own, so the light baked for a
    vertex under one is next to none. It gets the light of the film, or where that
    does not reach, of the lit stones around."""
    light = (slice(6, 8), slice(12, 19))
    ground = [n for n, job in enumerate(jobs) if job[3] in (9, 10, 11, 12)]
    rows = np.concatenate([jobs[n][0] for n in ground])
    p = np.concatenate([jobs[n][0][:, :6].copy().view("<i2") * jobs[n][2] + np.array(places[n][:3]) for n in ground])
    film = np.concatenate([np.full(len(jobs[n][0]), jobs[n][3] == 12) for n in ground])
    top = np.flatnonzero(rows[:, 19] > 128)
    tint = lambda r: r[:, 12:15].astype("f4").sum(1)
    around = cKDTree(p[top]).query(p[top], 32, distance_upper_bound=0.8, workers=-1)[1]
    around = np.where(around == len(top), np.arange(len(top))[:, None], around)
    near = tint(rows[top])[around]
    usual = np.median(near, 1)
    dark = np.flatnonzero((tint(rows[top]) < 0.72 * usual) & ~film[top])
    # Of the stones as bright as most, the one with the most sun: others lie
    # under the paving themselves.
    sun = rows[top][:, 16:18].astype("f4").sum(1)[around[dark]] + 1000.0 * film[top][around[dark]]
    best = np.where(near[dark] > 0.85 * usual[dark, None], sun, -1.0).argmax(1)
    source = top[around[dark, best]]
    for part in light:
        rows[top[dark], part] = rows[source, part]
    at = 0
    for n in ground:
        jobs[n][0][:] = rows[at : at + len(jobs[n][0])]
        at += len(jobs[n][0])
    print(len(dark), "of", len(top), "vertices of the paving under puddles")


def settle(p):
    """The land's vertices, 1.5 m apart: next to a step they go down to its foot,
    or the land would slope across the steps."""
    info = json.loads((SRC / "paving-height.json").read_text())
    height = np.fromfile(SRC / "paving-height.bin", "<u2").reshape(info["height"], info["width"]) * 0.001 + 70
    reach = int(np.ceil(1.6 * info["scale"]))
    foot = minimum_filter(np.where(height > 70, height, np.inf), 2 * reach + 1)
    i, j = (np.rint((p[:, k] - info[o]) * info["scale"]).astype(int) for k, o in ((0, "ox"), (1, "oy")))
    down = foot[j.clip(0, info["height"] - 1), i.clip(0, info["width"] - 1)] - 0.145
    low = np.isfinite(down) & (p[:, 2] - down > 0.25)
    print(low.sum(), "vertices of the land beside steps")
    p = np.where(low[:, None], np.stack([p[:, 0], p[:, 1], down], 1), p)
    return np.rint((p - [0.0, 320.0, 86.0]) * 128).astype("<i2").view("u1").reshape(-1, 6)


def bedded(land, faces, jobs, places):
    """Marks the faces of the paving that have the land just below: from afar it
    can stand in for them, and for the covers of drains. Those on steps and in courts stay pieces apart."""
    across = 129
    x, y, z = land.reshape(-1, across, 3).transpose(2, 0, 1)
    there = np.zeros(z.shape, bool)
    there.flat[faces[::2].min(1)] = True
    step = [x[0, 1] - x[0, 0], y[1, 0] - y[0, 0]]
    for n, (rows, corners, unit, material, *_) in enumerate(jobs):
        if material not in (0, 9, 10, 11, 12) or not len(corners):
            continue
        p = rows[:, :6].copy().view("<i2") * unit + np.array(places[n][:3])
        u, v = (p[:, 0] - x[0, 0]) / step[0], (p[:, 1] - y[0, 0]) / step[1]
        i, j = np.floor(u).astype(int).clip(0, z.shape[1] - 2), np.floor(v).astype(int).clip(0, z.shape[0] - 2)
        u, v = u - i, v - j
        a, b, c, d = z[j, i], z[j, i + 1], z[j + 1, i], z[j + 1, i + 1]
        floor = np.where(u > v, a + u * (b - a) + v * (d - b), a + v * (c - a) + u * (d - c))
        good = there[j, i] & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1) & (p[:, 2] - floor < 0.33)
        # Of the ironwork only the covers in the paving.
        good &= (material > 0) | (p[:, 2] - floor > 0)
        jobs[n] = (*jobs[n][:5], ~good[corners].all(1), jobs[n][6])


def scene():
    """Every piece of the street at every level, for `sight` to choose from."""
    city = asset("city")
    n, parts = struct.unpack_from("<II", city, 4)
    batches = np.frombuffer(city, BATCH, n, 12)
    mesh = [np.frombuffer(asset(f"mesh{i}"), "u1") for i in range(parts)]
    tree, colours, strengths, _ = emitters()
    jobs, places = [], []
    for b, (raw, faces) in zip(batches, complete(batches, mesh)):
        glow = None
        if b["material"] in (0, 7, 8):
            p = raw[:, :6].copy().view("<i2") * float(b["unit"]) + b["origin"]
            distance, near = tree.query(p[faces].mean(1))
            hit = distance < 0.004
            colour, strength = np.ones((len(p), 3)), np.zeros(len(p))
            for k in range(3):
                colour[faces[hit, k]] = colours[near[hit]]
                strength[faces[hit, k]] = strengths[near[hit]]
            glow = (colour, strength)
        rows = convert(raw, faces, float(b["unit"]), b["origin"].astype("f8"), int(b["material"]), glow)
        jobs.append((rows, faces.astype("i8"), float(b["unit"]), int(b["material"]), PIECE, None, None))
        places.append((*b["origin"], b["unit"], b["material"]))
    whole(jobs, places)
    hidden(jobs, places)
    drain(jobs, places)
    # The land under the setts, and the rooms behind windows.
    ground = asset("ground")
    at = 4
    for key in (13, 0):
        v, i = struct.unpack_from("<II", ground, at)
        faces = np.frombuffer(ground, "<u2", i, at + 8 + v * 16).reshape(-1, 3)
        rows = convert(np.frombuffer(ground, "u1", v * 16, at + 8), faces, 1 / 128, np.array([0.0, 320.0, 86.0]), 12 if key else 0)
        if key:
            rows[:, :6] = settle(rows[:, :6].copy().view("<i2") / 128 + [0.0, 320.0, 86.0])
            bedded(rows[:, :6].copy().view("<i2") / 128 + [0.0, 320.0, 86.0], faces, jobs, places)
        p = rows[:, :6].copy().view("<i2")[faces].astype("f8")
        if key:
            # Land faces up.
            down = lods.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] < 0
            faces = np.where(down[:, None], faces[:, ::-1], faces)
        jobs.append((rows, faces.astype("i8"), 1 / 128, key, PIECE * 2, None, None))
        places.append((0, 320, 86, 1 / 128, key))
        at += 8 + v * 16 + i * 2
    with ProcessPoolExecutor() as pool:
        made = list(pool.map(lods.pieces, jobs, chunksize=8))
    # A level is a range of vertices and a range of faces.
    table, vertices, triangles = [], [], []
    at_v = at_f = 0
    totals = np.zeros(len(ERRORS), "i8")
    for batch, (place, pieces) in enumerate(zip(places, made)):
        for levels in pieces:
            row, last = [], None
            for l, (v, f) in enumerate(levels):
                totals[l] += len(f)
                if last is None or f is not last[0]:
                    last = (f, (at_v, len(v), at_f, len(f)))
                    vertices.append(v)
                    triangles.append(f.astype("<u4"))
                    at_v += len(v)
                    at_f += len(f)
                row += last[1]
            table.append(struct.pack(f"<4fII{len(row)}I", *place, batch, *row))
    print(len(table), "pieces; triangles by level", dict(zip(ERRORS, totals.tolist())), "vertices", at_v)
    table, triangles, vertices = np.frombuffer(b"".join(table), "u1").copy(), np.concatenate(triangles), np.concatenate(vertices)
    soften(table, vertices, triangles)
    sections = {"errors": np.array(ERRORS, "<f4"), "pieces": table, "faces": triangles, "vertices": vertices}
    with open(OUT / "pieces.bin", "wb") as file:
        file.write(struct.pack("<4sI", b"EDP1", len(sections)))
        for name, data in sections.items():
            data = data if isinstance(data, bytes) else data.tobytes()
            file.write(struct.pack("<16sQ", name.encode(), len(data)) + data)
            print(f"  {name:9} {len(data) / 1e6:7.2f} MB")
    print("v by material (floor +y/-y, wall +z/-z):")
    for name, d in zip(MATERIALS, DIRECTION):
        print(f"  {name:8}", np.round(d / max(d.sum(), 1e-9), 2).tolist())


# Metres around a corner of each level from which it takes its colour.
AROUND = [0, 0, 0.1, 0.2, 0.45, 0.9, 1.8]


# Metres by which walls of each level stand out, and the materials that do.
LIFT = [0, 0, 0.01, 0.02, 0.03, 0.04, 0.05]
LIFTED = (1, 3, 5, 6)
# Colour of a joint between stones to theirs, as square roots.
JOINT = 0.9


def spread(size):
    """Points on faces of `size`, the root of their area, two or more to a length
    of 1: the face of each and its share of the corners."""
    many = np.ceil(size * 2).clip(1, 12).astype("i8")
    faces, shares = [], []
    for n in np.unique(many):
        i, j = (a.ravel() for a in np.mgrid[:n, :n])
        # The middles of the n * n triangles that a face splits into.
        up, down = i + j < n, i + j < n - 1
        at = np.concatenate([np.stack([i, j], 1)[up] + 1 / 3, np.stack([i, j], 1)[down] + 2 / 3]) / n
        mine = np.flatnonzero(many == n)
        faces.append(np.repeat(mine, len(at)))
        shares.append(np.tile(np.c_[at, 1 - at.sum(1)], (len(mine), 1)).astype("f4"))
    return np.concatenate(faces), np.concatenate(shares)


def soften(table, vertices, faces):
    """Every stone of the survey has a colour of its own, and walls are stones
    before a dark backing. Coarse levels span several stones, and the backing
    comes through between them. So a corner of a coarse level takes the mean of
    all stones around it that look the same way, and moves out of the wall a
    little. A backing, which has one mesh for all levels,
    is no darker than joints are. The order of vertices and faces stays."""
    words = table.view("<u4").reshape(-1, 6 + 4 * len(ERRORS))
    origin, unit = words[:, :3].copy().view("<f4"), words[:, 3].copy().view("<f4")
    # Each level is a span of vertices and one of faces; levels can share them.
    spans = words[:, 6:].reshape(-1, 4)
    owner, level = [a.ravel() for a in np.indices((len(words), len(ERRORS)))]
    spans, first, shared = np.unique(spans, axis=0, return_index=True, return_counts=True)
    owner, level = owner[first], level[first]
    keep = spans[:, 3] > 0
    spans, owner, level, shared = spans[keep], owner[keep], level[keep], shared[keep]
    assert (np.diff(spans[:, 0].astype("i8")) == spans[:-1, 1]).all() and spans[0, 0] == 0
    by_vertex, by_face = np.repeat(np.arange(len(spans)), spans[:, 1]), np.repeat(np.arange(len(spans)), spans[:, 3])
    order = np.argsort(spans[:, 2])
    assert (np.diff(spans[order, 2].astype("i8")) == spans[order, 3][:-1]).all()
    by_face = np.repeat(order, spans[order, 3])
    material = words[owner, 4]
    place = vertices[:, :6].copy().view("<i2").astype("f4") * unit[owner][by_vertex][:, None] + (origin[owner] - [0, 320, 86]).astype("f4")[by_vertex]
    corner = faces.astype("i8") + spans[by_face, 0].astype("i8")[:, None]
    a, b, c = (place[corner[:, k]] for k in range(3))
    normal = lods.cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1)
    centre = (a + b + c) / 3
    full = np.stack([sum(np.bincount(corner[:, k], normal[:, d], len(place)) for k in range(3)) for d in range(3)], 1)
    full /= np.maximum(np.linalg.norm(full, axis=1, keepdims=True), 1e-20)
    normal /= np.maximum(area, 1e-20)[:, None]
    # Light in place of its square root; the lamps' has a sign for the circuit.
    light = vertices[:, 12:18].astype("f4")
    # Out of the backing's way.
    lift = np.where(np.isin(material, LIFTED), np.array(LIFT)[level], 0) / unit[owner]
    back = np.minimum(np.array(ERRORS)[level] + 0.01, 0.1) / unit[owner]
    codes = vertices[:, :6].copy().view("<u2").astype("i8")
    _, weld = np.unique(codes[:, 0] | codes[:, 1] << 16 | codes[:, 2] << 32, return_inverse=True)
    _, weld = np.unique(weld.ravel() * len(spans) + by_vertex, return_inverse=True)
    weld = weld.ravel()
    out = np.stack([np.bincount(weld, full[:, d])[weld] for d in range(3)], 1)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-20)
    # What is no higher than the paving beside it stays behind the kerb. A wall
    # that bends is straight in a coarse level, and so as far in front of itself
    # as the level's error: it draws back by that.
    walls = np.flatnonzero((lift > 0)[by_face])
    part = np.zeros(weld.max() + 1, "i8")
    part[weld[corner[walls]]] = lods.parts(weld[corner[walls]])[:, None] + 1
    part = part[weld]
    top = np.full(part.max() + 1, -np.inf)
    np.maximum.at(top, part, place[:, 2])
    paving = np.flatnonzero((np.isin(material, (9, 10, 11)) & (level == 0))[by_face] & (normal[:, 2] > 0.7))
    # Slabs of a kerb are long: their corners tell where they are, too.
    known = np.concatenate([centre[paving], place[corner[paving]].reshape(-1, 3)])
    known = known[np.unique((known * 20).round().astype("i8"), axis=0, return_index=True)[1]]
    tree = cKDTree(known[:, :2])
    beside = np.full(len(place), -np.inf)
    some = np.flatnonzero((lift > 0)[by_vertex])
    for some in np.array_split(some, len(some) // 500_000 + 1):
        distance, near = tree.query(place[some, :2], 24, distance_upper_bound=1, workers=-1)
        beside[some] = np.where(np.isfinite(distance), np.append(known[:, 2], -np.inf)[near], -np.inf).max(1)
    low = np.zeros(len(top), bool)
    low[part[beside > top[part] - 0.1]] = True
    low[0] = False
    print(f"  {low.sum()} of {len(low) - 1} parts of walls lie under the paving")
    moved = vertices[:, :6].copy().view("<i2") + out * np.where(low[part], -back[by_vertex], lift[by_vertex])[:, None]
    vertices[:, :6] = np.rint(moved).clip(-32767, 32767).astype("<i2").view("u1")
    light[:, 3] -= 128
    light *= np.abs(light)

    def write(some, colour, dim=None):
        """The corners `some` get `colour`, or `dim` of it if they were darker."""
        root = np.sign(colour) * np.sqrt(np.abs(colour))
        if dim:
            old = vertices[some, 12:18].astype("f4") - [0, 0, 0, 128, 0, 0]
            root = np.where(np.abs(old) < np.abs(root) * dim, root * dim, old)
        root[:, 3] += 128
        vertices[some, 12:18] = np.rint(root).clip(0, 255)

    # The first levels of paving are stone by stone, but their corners are where
    # the stones' bevels ended, with the light of a slope. The top of the same
    # stone has it a little farther in. Below is the mortar: height counts more.
    CLOSE = np.array([0.05, 0.05, 0.01], "f4")
    ground = np.isin(material, (9, 10, 11))
    source = np.flatnonzero((ground & (level == 0))[by_face] & (normal[:, 2] > 0.9))
    of, at = spread(np.sqrt(area[source]) / CLOSE[0])
    of = source[of]
    tree = cKDTree((place[corner[of]] * at[:, :, None]).sum(1) / CLOSE, balanced_tree=False)
    for l in range(2, 5):
        mine = np.flatnonzero((ground & (level == l))[by_face])
        part = lods.parts(weld[corner[mine]])
        some, first = np.unique(corner[mine], return_index=True)
        part = np.repeat(part, 3)[first]
        middle = np.stack([np.bincount(part, place[some, k]) for k in range(3)], 1) / np.bincount(part)[:, None]
        top = full[some, 2] > 0.7
        some, part = some[top], part[top]
        distance, near = tree.query((place[some] * 0.75 + middle[part] * 0.25) / CLOSE, 6, workers=-1)
        weight = np.exp(-distance * distance)[:, :, None] + 1e-20
        found = (light[corner[of[near]]] * at[near][:, :, :, None]).sum(2)
        # A stone that is not on top of the full mesh keeps what it has.
        have = distance[:, 0] < 2.5
        write(some[have], ((found * weight).sum(1) / weight.sum(1))[have])
        print(f"  level {l} of the paving: {have.sum()} of {len(have)} corners on top")
    # A quarter turn is as far as twice the radius.
    TURN = 1.4
    for group in ((1, 2, 3, 4, 5, 6), (9, 10, 11)):
        mine = np.isin(material, group)
        backing = mine & (shared >= 5) & np.isin(material, LIFTED)
        source = np.flatnonzero((mine & (level == 0) & ~backing)[by_face])
        for l, radius in enumerate(AROUND):
            target = np.flatnonzero((mine & (level == l) if l else backing)[by_vertex])
            radius = radius or 0.9
            # Paving is stone by stone up to level 4 and walls are up to 3, with the
            # stones' own colours.
            if 0 < l < (5 if group[0] == 9 else 4) or not len(target):
                continue
            of, at = spread(np.sqrt(area[source]) / radius)
            of = source[of]
            colour = (light[corner[of]] * at[:, :, None]).sum(1)
            size = area[of] / np.bincount(of, minlength=len(area))[of]
            tree = cKDTree(np.hstack([(place[corner[of]] * at[:, :, None]).sum(1) / radius, normal[of] * TURN]).astype("f4"), balanced_tree=False)
            for some in np.array_split(target, len(target) // 200_000 + 1):
                distance, near = tree.query(np.hstack([place[some] / radius, full[some] * TURN]), 48, workers=-1)
                weight = size[near] * np.exp(-distance * distance) + 1e-20
                mean = (colour[near] * weight[:, :, None]).sum(1) / weight.sum(1)[:, None]
                write(some, mean, JOINT if l == 0 else None)
            print(f"  level {l} of {group}: {len(target)} corners", flush=True)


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


# Exponents that soften the stains of the stone: without anisotropic filtering
# and at 720 lines they would flicker. The Vita cook has 0.51 and 0.64.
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
    if "ground" in sys.argv[2:]:
        basins()
        bed()
        sky()
        sys.exit()
    if "textures" not in sys.argv[2:]:
        scene()
    if "scene" not in sys.argv[2:]:
        textures()
