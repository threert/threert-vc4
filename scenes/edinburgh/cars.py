"""Normals for the reduced cars. The Vita cook keeps some vertices of the original
surface with their normals, and many of those lie on the rounded edge of a panel:
the reflection in the coat then bends over the whole panel. Here every vertex gets
the normal that makes the reduced surface look like the original one, by least
squares over points all over it. Number plates come forward, out of the bumper.
    python scenes/edinburgh/cars.py <EdinburghRT checkout>
"""
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

OUT = Path("out/edinburgh")
# Metres between points on the original surface and on the reduced one.
SPACING = (0.004, 0.008)
FORWARD = {"plates": 0.012, "ink": 0.0135, "badge": 0.004}
random = np.random.default_rng(1)


def originals():
    """Per car: name -> (positions, normals, shade, triangles, levels)."""
    raw = (OUT / "cars.raw").read_bytes()
    at, cars, car = 0, [], {}

    def take(kind, count, across=3):
        nonlocal at
        at += count * across * 4
        return np.frombuffer(raw, kind, count * across, at - count * across * 4).reshape(-1, across)

    while at < len(raw):
        name = raw[at : at + 16].rstrip(b"\0").decode()
        n, faces, *near = struct.unpack_from("<5I", raw, at + 16)
        at += 36
        if not name:
            cars.append(car)
            car = {}
            continue
        mesh = [take("<f4", n), take("<f4", n), take("<f4", n, 1), take("<u4", faces).astype("i8"), *(take("<u4", count).astype("i8") for count in near)]
        if name in car:
            old = car[name]
            mesh = [np.concatenate([a, b + (len(old[0]) if k > 2 else 0)]) for k, (a, b) in enumerate(zip(old, mesh))]
        car[name] = mesh
    return cars


def spread(p, faces, spacing, least):
    """Points on the triangles: which one, and where in it."""
    a, b, c = (p[faces[:, k]] for k in range(3))
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    count = np.floor(area / spacing**2 + random.random(len(area))).astype("i8").clip(least)
    face = np.repeat(np.arange(len(faces)), count)
    u, v = np.sqrt(random.random(len(face))), random.random(len(face))
    return face, np.stack([1 - u, u * (1 - v), u * v], 1), (area / np.maximum(count, 1))[face]


def fit(name, p, normals, levels, original):
    """New normals for the vertices of `levels`, which lie on `original`."""
    points, theirs, _, triangles, *_ = original
    face, where, _ = spread(points, triangles, SPACING[0], 1)
    surface = np.einsum("nk,nkj->nj", where, points[triangles[face]])
    looks = np.einsum("nk,nkj->nj", where, theirs[triangles[face]])
    looks /= np.maximum(np.linalg.norm(looks, axis=1), 1e-9)[:, None]
    tree = cKDTree(surface)
    rows, columns, values, targets, total = [], [], [], [], 0
    for faces, weight in levels:
        if not len(faces):
            continue
        face, where, area = spread(p, faces, SPACING[1], 12)
        at = np.einsum("nk,nkj->nj", where, p[faces[face]])
        now = np.einsum("nk,nkj->nj", where, normals[faces[face]])
        # The nearest point that looks about the same way, not the inside of a gap.
        distance, near = tree.query(at, 12, distance_upper_bound=0.04, workers=-1)
        alike = np.einsum("nkj,nj->nk", np.append(looks, [[0, 0, 0]], 0)[near], now) > 0.5
        distance = np.where(alike, distance, np.inf)
        best = distance.argmin(1)
        good = np.isfinite(distance[np.arange(len(at)), best])
        share = np.sqrt(area[good] * weight)[:, None]
        n = good.sum()
        rows.append(np.repeat(np.arange(total, total + n), 3))
        columns.append(faces[face[good]].ravel())
        values.append((where[good] * share).ravel())
        targets.append(looks[near[good, best[good]]] * share)
        total += n
    m = csr_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), (total, len(p)))
    square = m.T @ m
    # A little of the old normal, where few points say anything.
    keep = square.diagonal() * 0.02 + 1e-9
    made = spsolve((square + diags(keep)).tocsc(), m.T @ np.concatenate(targets) + normals * keep[:, None])
    made /= np.maximum(np.linalg.norm(made, axis=1), 1e-9)[:, None]
    b = np.concatenate(targets)
    error = lambda n: np.degrees(np.sqrt((np.linalg.norm(m @ n - b, axis=1) ** 2).sum() / (b**2).sum()))
    print(f"  {name:10} {len(levels[0][0]):6} triangles: {error(normals):5.1f} degrees off, now {error(made):5.1f}")
    return made


def main():
    data = Path(sys.argv[1], "out/vita/edrt-rigid.bin").read_bytes()
    assert data[:4] == b"ERG3"
    cars, at, out = originals(), 4, [data[:4]]
    for part in range(4):
        n, *counts = struct.unpack_from("<4I", data, at)
        at += 16
        vertices = np.frombuffer(data, "<i2", n * 12, at).reshape(n, 12).copy()
        at += n * 24
        levels = []
        for count in counts:
            levels.append(np.frombuffer(data, "<u2", count, at).reshape(-1, 3).astype("i8"))
            at += count * 2
        # Each level but the nearest takes everything from the level before: what
        # the Vita has for this distance shows holes at this size. The second one
        # has the nearest wheels, which have an axle, and the nearest glass.
        levels[2] = levels[1]
        whole = (vertices[:, 6:9] != 0).any(1) if part % 2 == 0 else np.ones(n, bool)
        levels[1] = np.concatenate([levels[1][~whole[levels[1]].all(1)], levels[0][whole[levels[0]].all(1)]])
        p, normals = vertices[:, :3] / 8192.0, vertices[:, 3:6] / 32766.0
        # Which mesh of the original a vertex is of: same place, same normal.
        owner, least = np.full(n, -1), np.full(n, 0.02)
        car = cars[part // 2]
        names = list(car)
        for k, name in enumerate(names):
            distance, _ = cKDTree(np.hstack([car[name][0], car[name][1] * 0.05])).query(np.hstack([p, normals * 0.05]), distance_upper_bound=0.002)
            better = distance < least
            owner[better], least[better] = k, distance[better]
        owner[(vertices[:, 6:9] != 0).any(1)] = -1
        print(["Ultra Red", "Ultra Red, glass", "Pearl White", "Pearl White, glass"][part])
        for k, name in enumerate(names):
            points, theirs, shade, _, *near = car[name]
            if not (owner == k).any():
                continue
            if len(near[0]):
                # Vertices of its own, with the same surface.
                look = vertices[owner == k][:, 9:].copy().view("u1").astype("f8")
                base = np.median(look[:, 2:5] / np.maximum(look[:, 5:], 1) * 255, 0)
                used, corners = np.unique(np.concatenate(near), return_inverse=True)
                more = np.zeros((len(used), 12), "<i2")
                more[:, :3] = np.rint(points[used] * 8192)
                more[:, 3:6] = np.rint(theirs[used] * 32766)
                root = np.sqrt(np.maximum(shade[used], 0))
                more[:, 9:] = np.rint(np.hstack([np.tile(np.median(look[:, :2], 0), (len(used), 1)), base * root, root * 255])).clip(0, 255).astype("u1").view("<i2")
                for level, faces in enumerate(np.split(corners.reshape(-1, 3) + len(vertices), np.cumsum([len(f) for f in near[:-1]]))):
                    levels[level] = np.concatenate([levels[level][~(owner[levels[level]] == k).all(1)], faces])
                vertices, owner = np.concatenate([vertices, more]), np.append(owner, np.full(len(used), k))
                p, normals = vertices[:, :3] / 8192.0, vertices[:, 3:6] / 32766.0
            mine = [f[(owner[f] == k).all(1)] for f in levels]
            if name in FORWARD:
                # The bumper has corners at the same places: only what has the plate's finish.
                some = owner == k
                look = vertices[:, 9:].copy().view("u1")
                some &= (np.abs(look.astype("i4") - np.median(look[some], 0)) < 40).all(1)
                vertices[some, 0] += np.rint(np.sign(p[some, 0]) * FORWARD[name] * 8192).astype("<i2")
            elif len(mine[0]) > 20:
                some = np.unique(np.concatenate([f.ravel() for f in mine]))
                new = np.full(len(vertices), -1)
                new[some] = np.arange(len(some))
                made = fit(name, p[some], normals[some], list(zip([new[f] for f in mine], (1, 0.5, 0.2))), car[name])
                vertices[some, 3:6] = np.rint(made * 32766).astype("<i2")
        # Vertices in the order the near level needs them, without those nothing uses.
        corners = np.concatenate([f.ravel() for f in levels])
        used, first, place = np.unique(corners, return_index=True, return_inverse=True)
        order = np.argsort(first)
        rank = np.empty(len(used), "i8")
        rank[order] = np.arange(len(used))
        vertices, corners = vertices[used[order]], rank[place.ravel()].astype("<u2")
        assert len(vertices) < 65536
        print(f"  {len(vertices)} vertices, {[len(f) for f in levels]} triangles")
        out += [struct.pack("<4I", len(vertices), *(f.size for f in levels)), vertices.tobytes(), corners.tobytes()]
    (OUT / "rigid.bin").write_bytes(b"".join(out) + data[at:])


main()
