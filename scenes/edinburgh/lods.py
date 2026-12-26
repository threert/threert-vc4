"""Levels of detail of one piece: each level is the mesh at a bounded error.

Faces of the survey do not share vertices across creases or texture seams, so
the simplifier sees the mesh welded by position. The corners of what is left
then take their attributes back from the original faces around them.
"""

import ctypes

import meshoptimizer
import numpy as np
from meshoptimizer._loader import lib
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Largest distance, in metres, between a level and the full mesh.
ERRORS = [0.0, 0.005, 0.012, 0.03, 0.075, 0.19, 0.45]
ABSOLUTE, PRUNE = 1 << 2, 1 << 3
# A change of baked light that may go together with the error of a level.
TOLERANCE = np.array([0.1, 0.1, 0.1, 0.1, 0.2, 0.2], "f4")


def cross(a, b):
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


def octahedral(n):
    n = n / np.maximum(np.abs(n).sum(1, keepdims=True), 1e-9)
    xy = n[:, :2]
    fold = (1 - np.abs(xy[:, ::-1])) * np.where(xy >= 0, 1, -1)
    return np.where(n[:, 2:] < 0, fold, xy)


def simplify(faces, position, light, weights, error, lock):
    """meshopt_simplifyWithAttributes: the package's own wrapper of this one
    declares no argument types."""
    out = np.zeros(faces.size, "u4")
    pointer = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    call = lib.meshopt_simplifyWithAttributes
    call.restype = ctypes.c_size_t
    size, void = ctypes.c_size_t, ctypes.c_void_p
    call.argtypes = [void, void, size, void, size, size, void, size, void, size, void, size, ctypes.c_float, ctypes.c_uint, void]
    n = call(pointer(out), pointer(faces), faces.size, pointer(position), len(position), 12, pointer(light), 4 * light.shape[1], pointer(weights), light.shape[1], pointer(lock), 0, error, ABSOLUTE | PRUNE, None)
    return out[:n].astype("i8").reshape(-1, 3)


def level(rows, position, uv, faces, error, cloth=False):
    """Vertex rows and faces of `faces` at `error`."""
    used, local = np.unique(faces, return_inverse=True)
    local = local.reshape(-1, 3)
    p = position[used]
    _, first, weld = np.unique(rows[used, :6].copy().view("<i2"), axis=0, return_index=True, return_inverse=True)
    weld = weld.reshape(-1)
    count = len(first)
    welded = weld[local]
    keep = (welded[:, 0] != welded[:, 1]) & (welded[:, 1] != welded[:, 2]) & (welded[:, 0] != welded[:, 2])
    welded, local = welded[keep], local[keep]
    if not len(welded):
        return None
    q = p[first].astype("f4")
    light = rows[used][:, [12, 13, 14, 15, 16, 17]] / np.float32(255)
    mean = np.stack([np.bincount(weld, light[:, k], count) for k in range(6)], 1) / np.bincount(weld, minlength=count)[:, None]
    # A cloth's colours are faces side by side: their borders have to stay.
    low, high = np.full((count, 3), np.inf), np.zeros((count, 3))
    np.minimum.at(low, weld, light[:, :3])
    np.maximum.at(high, weld, light[:, :3])
    lock = ((high - low).max(1) > 0.35).astype("u1") if cloth else np.zeros(count, "u1")
    scale = max(float(np.ptp(q, 0).max()), 1e-6)
    made = simplify(np.ascontiguousarray(welded.astype("u4").ravel()), np.ascontiguousarray(q), np.ascontiguousarray(mean.astype("f4")), (error / scale / TOLERANCE).astype("f4"), error, lock)
    if not len(made):
        return None

    # The original corners at each welded position, in order of position.
    a, b, c = (p[local[:, k]] for k in range(3))
    normal = cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(area, 1e-12)[:, None]
    corner = np.argsort(welded.ravel(), kind="stable")
    start = np.searchsorted(welded.ravel()[corner], np.arange(count + 1))
    # For each new corner, the original one whose face turns the same way.
    A, B, C = (q[made[:, k]].astype("f8") for k in range(3))
    want = cross(B - A, C - A)
    size = np.linalg.norm(want, axis=1)
    want /= np.maximum(size, 1e-12)[:, None]
    ask = made.ravel()
    lengths = start[ask + 1] - start[ask]
    offsets = np.cumsum(lengths) - lengths
    owner = np.repeat(np.arange(len(ask)), lengths)
    found = corner[np.arange(lengths.sum()) - offsets[owner] + start[ask][owner]]
    score = (normal[found // 3] * want[owner // 3]).sum(1) + 0.02 * np.minimum(area[found // 3] / np.maximum(size[owner // 3], 1e-9), 1)
    best = np.lexsort((score, owner))[offsets + lengths - 1]
    chosen = found[best].reshape(-1, 3)
    vertex = local.reshape(-1)[chosen]
    # Texture coordinates of the three corners come from one face's plane.
    face = np.take_along_axis(chosen, score[best].reshape(-1, 3).argmax(1)[:, None], 1)[:, 0] // 3
    fa, fb, fc = (local[face, k] for k in range(3))
    e1, e2, nn = p[fb] - p[fa], p[fc] - p[fa], normal[face]
    denominator = np.maximum(area[face], 1e-12)[:, None]
    g1, g2 = cross(e2, nn) / denominator, cross(nn, e1) / denominator
    d1, d2 = uv[used][fb] - uv[used][fa], uv[used][fc] - uv[used][fa]
    corners = np.stack([A, B, C], 1) - p[fa][:, None]
    s, t = (corners * g1[:, None]).sum(2), (corners * g2[:, None]).sum(2)
    predicted = uv[used][fa][:, None] + s[:, :, None] * d1[:, None] + t[:, :, None] * d2[:, None]
    actual = uv[used][vertex]
    same = np.abs(predicted - actual).max((1, 2)) < 0.03
    result = rows[used][vertex]
    if not same.all():
        shift = np.rint(predicted.mean(1, keepdims=True) - 0.5)
        fresh = (np.rint((predicted - shift) * 256) / 256).astype("<f2")
        result[~same, :, 8:12] = fresh[~same].view("u1").reshape(-1, 3, 4)
    return result.reshape(-1, 20)


def indexed(corners):
    """Vertices and faces of corner rows, both in the order the GPU likes."""
    words = np.ascontiguousarray(corners).view(np.dtype((np.void, 20))).ravel()
    unique, inverse = np.unique(words, return_inverse=True)
    index = inverse.reshape(-1).astype("u4")
    out = np.zeros_like(index)
    meshoptimizer.optimize_vertex_cache(out, index, len(index), len(unique))
    first = np.unique(out, return_index=True)[1]
    order = np.zeros(len(unique), "u4")
    seen = np.argsort(first)
    order[seen] = np.arange(len(seen), dtype="u4")
    return unique.view("u1").reshape(-1, 20)[seen], order[out].reshape(-1, 3)


def pieces(job):
    """A batch in pieces of about `size` metres, whole connected parts each, and
    every level of each piece: (material, [(rows, faces) per level])."""
    rows, faces, unit, material, size = job
    position = rows[:, :6].copy().view("<i2") * unit
    uv = rows[:, 8:12].copy().view("<f2").astype("f8")
    weld = np.unique(rows[:, :6].copy().view("<i2"), axis=0, return_inverse=True)[1].reshape(-1)
    w = weld[faces]
    n = weld.max() + 1
    edges = coo_matrix((np.ones(len(w) * 2, "u1"), (np.r_[w[:, 0], w[:, 1]], np.r_[w[:, 1], w[:, 2]])), (n, n))
    part = np.unique(connected_components(edges, False)[1][w[:, 0]], return_inverse=True)[1].reshape(-1)
    low, high = np.full((part.max() + 1, 3), np.inf), np.full((part.max() + 1, 3), -np.inf)
    for k in range(3):
        np.minimum.at(low, part, position[faces[:, k]])
        np.maximum.at(high, part, position[faces[:, k]])
    place = np.floor((low + high) / 2 / size).astype("i8")
    group = np.unique(place, axis=0, return_inverse=True)[1].reshape(-1)[part]
    made = []
    for g in range(group.max() + 1):
        mine = faces[group == g]
        levels = []
        for error in ERRORS:
            corners = rows[mine.reshape(-1)] if error == 0 else level(rows, position, uv, mine, error, material == 0)
            if corners is None:
                levels.append((np.zeros((0, 20), "u1"), np.zeros((0, 3), "u4")))
            elif levels and len(corners) // 3 > 0.9 * len(levels[-1][1]):
                levels.append(levels[-1])
            else:
                levels.append(indexed(corners))
        made.append(levels)
    return made
