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
from scipy.spatial import cKDTree

# Largest distance, in metres, between a level and the full mesh.
ERRORS = [0.0, 0.005, 0.012, 0.03, 0.075, 0.19, 0.45]
ABSOLUTE, PRUNE = 1 << 2, 1 << 3
# A change of baked light that may go together with the error of a level.
TOLERANCE = np.array([0.04, 0.04, 0.04, 0.05, 0.1, 0.1], "f4")


def cross(a, b):
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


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


def level(rows, position, uv, faces, error, material, fixed=None):
    """Vertex rows and faces of `faces` at `error`; vertices that are `fixed` stay."""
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
    lock = ((high - low).max(1) > 0.35).astype("u1") if material == 0 else np.zeros(count, "u1")
    if fixed is not None:
        np.maximum.at(lock, weld, fixed[used])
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
    if material in (9, 10, 11):
        # A slab's bevel can end up in its top: mirror by the new face.
        x = ((np.abs(want[:, 2]) - 0.77) / 0.195).clip(0, 1)
        result[:, :, 19] = np.rint(x * x * (3 - 2 * x) * 255)[:, None]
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


def parts(faces):
    """The number of the connected part that each face belongs to."""
    n = faces.max() + 1
    edges = coo_matrix((np.ones(len(faces) * 2, "u1"), (np.r_[faces[:, 0], faces[:, 1]], np.r_[faces[:, 1], faces[:, 2]])), (n, n))
    return np.unique(connected_components(edges, False)[1][faces[:, 0]], return_inverse=True)[1].reshape(-1)


def extents(position, faces, part):
    """Each part's middle, its own axes from the shortest to the longest, and its
    lowest and highest places along them."""
    p, n = position[faces].reshape(-1, 3), part.max() + 1
    own = np.repeat(part, 3)
    count = np.bincount(own, minlength=n)[:, None]
    middle = np.stack([np.bincount(own, p[:, k], n) for k in range(3)], 1) / count
    d = p - middle[own]
    spread = np.stack([np.bincount(own, d[:, i] * d[:, j], n) for i in range(3) for j in range(3)], 1).reshape(-1, 3, 3)
    axes = np.linalg.eigh(spread)[1]
    along = np.einsum("ij,ijk->ik", d, axes[own])
    low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    np.minimum.at(low, own, along)
    np.maximum.at(high, own, along)
    return middle, axes, low, high


def limbs(position, faces, part):
    """The thickness of the limb of a tree each face belongs to, 0 for the others.
    A tree is where many thin parts stand at a slant."""
    a, b, c = (position[faces[:, k]] for k in range(3))
    area = np.bincount(part, np.linalg.norm(cross(b - a, c - a), axis=1) / 2)
    middle, axes, low, high = extents(position, faces, part)
    length = (high - low)[:, 2]
    thick = area / np.pi / np.maximum(length, 1e-6)
    thin = (length > 6 * thick) & (thick < 0.5)
    slant = thin & (length > 0.08) & (thick < 0.05) & (np.abs(axes[:, :, 2]).max(1) < 0.97)
    cell, own = np.unique(np.floor(middle / 2).astype("i8"), axis=0, return_inverse=True)
    dense = np.bincount(own.reshape(-1), slant) >= 60
    if not dense.any():
        return np.zeros(len(faces))
    # And the slanting ones in the cells around, where the crown ends.
    beside = cKDTree(cell[dense]).query(cell, distance_upper_bound=1.8)[0]
    reach = beside[own.reshape(-1)]
    return np.where(thin & ((reach == 0) | (slant & (reach < 1.8))), thick, 0)[part]


def twigs(rows, unit, faces, part, shape, thick, error):
    """The thin limbs as prisms of three sides, then as two triangles or one that
    come to a point. When they are thinner than a pixel some stand for all, as
    much thicker."""
    middle, axes, low, high = shape
    length = (high - low)[:, 2]
    ids, first = np.unique(part, return_index=True)
    share = (7 * thick[ids] / error).clip(0.02, 1)
    # The same ones go first at every level, the short ones sooner.
    stays = np.random.default_rng(1).random(len(thick))[ids] < share * length[ids] / length[ids].mean()
    ids, first, share = ids[stays], first[stays], share[stays]
    if not len(ids):
        return None
    side = np.pi / 3 * thick[ids] / share
    turn = np.arange(3) * 2 * np.pi / 3
    centre = middle[ids] + np.einsum("ijk,ik->ij", axes[ids], np.c_[(low + high)[ids][:, :2] / 2, np.zeros(len(ids))])
    ring = (axes[ids][:, None, :, 0] * np.cos(turn)[None, :, None] + axes[ids][:, None, :, 1] * np.sin(turn)[None, :, None]) * (side / 3**0.5)[:, None, None]
    ends = [centre[:, None] + ring + (axes[ids][:, :, 2] * at[ids][:, None])[:, None] for at in (low[:, 2], high[:, 2])]
    p = np.concatenate(ends, 1)
    index = np.array([[k, (k + 1) % 3, 3 + k, (k + 1) % 3, 3 + (k + 1) % 3, 3 + k] for k in range(3)]).reshape(-1, 3)
    if error > 0.02:
        # They grow upwards.
        lower = (axes[ids][:, 2, 2] > 0)[:, None, None]
        base, tip = np.where(lower, ends[0], ends[1]), np.where(lower, ends[1], ends[0])
        foot, tip = base.mean(1), tip.mean(1)
        wide = (base[:, 1] - base[:, 2]) * 0.8
        deep = (base[:, 0] - foot) * 3**0.5 * 0.8
        p = np.stack([foot - wide, foot + wide, tip, foot - deep, foot + deep, tip], 1)
        index = np.array([[0, 1, 2], [3, 4, 5]])[: 2 if error < 0.05 else 1]
    count = np.bincount(part, minlength=len(thick))[ids, None] * 3
    colour = np.stack([np.bincount(np.repeat(part, 3), rows[faces.reshape(-1), k], len(thick))[ids] for k in range(12, 18)], 1) / count
    made = np.repeat(rows[faces[first, 0]][:, None], 6, 1)
    made[:, :, :6] = np.rint(p / unit).clip(-32767, 32767).astype("<i2").view("u1").reshape(-1, 6, 6)
    made[:, :, 12:18] = np.rint(colour)[:, None]
    return made[:, index].reshape(-1, 20)


def stones(position, faces, part):
    """Of every part the largest face, the axes along a wall with that face, the
    rectangle around what lies in its plane, how much of it that fills, and how
    deep the part is. Walls are stones of their own before a backing."""
    n = part.max() + 1
    corners = position[faces]
    normal = cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    area = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(area, 1e-12)[:, None]
    order = np.lexsort((area, part))
    face = order[np.flatnonzero(np.diff(part[order], append=-1))]
    out = normal[face]
    along = np.stack([-out[:, 1], out[:, 0], np.zeros(n)], 1)
    along /= np.maximum(np.linalg.norm(along, axis=1), 1e-9)[:, None]
    axes = np.stack([along, cross(out, along), out], 1)
    q = np.einsum("fcj,fkj->fck", corners, axes[part])
    front = ((normal * out[part]).sum(1) > 0.97) & (np.abs(q[:, :, 2] - q[face, :1, 2][part]).max(1) < 0.012)
    low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
    for k in range(3):
        np.minimum.at(low[:, :2], part[front], q[front, k, :2])
        np.maximum.at(high[:, :2], part[front], q[front, k, :2])
        np.minimum.at(low[:, 2], part, q[:, k, 2])
        np.maximum.at(high[:, 2], part, q[:, k, 2])
    size = high - low
    full = np.bincount(part[front], area[front] / 2, n) / np.maximum(size[:, 0] * size[:, 1], 1e-9)
    wall = (np.abs(out[:, 2]) < 0.3) & (size[:, 2] < 0.15) & (size[:, :2].min(1) > 0.05)
    high[:, 2] = q[face, 0, 2]
    return face, axes, low, high, np.where(wall, full, 0), size


def clusters(key, value, gap):
    """Numbers the values of each `key` that are nearer together than `gap`."""
    order = np.lexsort((value, key))
    split = (np.diff(key[order]) != 0) | (np.diff(value[order]) > gap)
    out = np.empty(len(key), "i8")
    out[order] = np.r_[0, np.cumsum(split)]
    return out


def courses(shape, some, error):
    """Joins the stones `some` that at `error` have joints thinner than a pixel:
    neighbours in a course, then courses that end at the same places. Returns one
    stone's face and the axes and the rectangle of each group."""
    face, axes, low, high, *_ = (a[some] for a in shape)
    if error < 0.05:
        return face, axes, low, high
    # One pair of axes for all the stones of a wall.
    out = np.rint(axes[:, 2] * 64)
    out /= np.linalg.norm(out, axis=1)[:, None]
    along = np.stack([-out[:, 1], out[:, 0], np.zeros(len(out))], 1)
    along /= np.linalg.norm(along, axis=1)[:, None]
    up = cross(out, along)
    middle = np.einsum("nk,nkj->nj", np.c_[(low + high)[:, :2] / 2, high[:, 2]], axes)
    half = (high - low) / 2
    x, y, z = ((middle * a).sum(1) for a in (along, up, out))
    # Low and high ends along both axes, and how far out.
    box = np.stack([x - half[:, 0], y - half[:, 1], x + half[:, 0], y + half[:, 1], z], 1)
    wall = clusters(np.unique(np.rint(out * 256), axis=0, return_inverse=True)[1].reshape(-1), z, 0.04)
    for a, tight in ((0, error / 6), (1, error)):
        b = 1 - a
        row = clusters(clusters(wall, box[:, b], tight), box[:, b + 2], tight)
        order = np.lexsort((box[:, a], row))
        one, two = box[order[:-1]], box[order[1:]]
        beside = (np.diff(row[order]) == 0) & (np.abs(two[:, a] - one[:, a + 2]) < 0.04)
        run = np.r_[0, np.cumsum(~beside)]
        # Light along a wall changes within some metres.
        far = box[order, a] - box[order, a][np.unique(run, return_index=True)[1]][run]
        first = np.unique(run * 1000 + (far / (error * 32)).astype("i8"), return_index=True)[1]
        box = np.concatenate([np.minimum.reduceat(box[order, :2], first), np.maximum.reduceat(box[order, 2:], first)], 1)
        face, wall, along, up, out = (v[order[first]] for v in (face, wall, along, up, out))
    if error > 0.1:
        # Nor do the joints between courses show.
        box += [-0.012, -0.012, 0.012, 0.012, 0]
    return face, np.stack([along, up, out], 1), box[:, [0, 1, 4]], box[:, 2:]


def shallow(rows, unit, faces, part, shape, some, depth):
    """The vertex rows with the parts `some` cut `depth` behind their largest face:
    a joint shows no more of a stone's sides, which at a low angle would cover
    more pixels than its face, one stone behind the other."""
    face, axes, low, high, _, size = shape
    vertices, first = np.unique(faces, return_index=True)
    own = np.repeat(part, 3)[first]
    vertices, own = vertices[some[own]], own[some[own]]
    p = rows[vertices, :6].copy().view("<i2") * unit
    out, plane = axes[own, 2], high[own, 2]
    behind = plane - (p * out).sum(1)
    # The face's normal can point into the stone.
    inside = (low[:, 2] + size[:, 2] - high[:, 2] > high[:, 2] - low[:, 2])[own]
    behind = np.where(inside, -behind, behind)
    p += (out * np.where(inside, -1, 1)[:, None]) * np.maximum(behind - depth, 0)[:, None]
    made = rows.copy()
    made[vertices, :6] = np.rint(p / unit).clip(-32767, 32767).astype("<i2").view("u1").reshape(-1, 6)
    return made


def rectangles(rows, unit, position, uv, faces, part, shape, some, error):
    """The parts `some` as the rectangle of their front. Each corner has the light
    of the nearest one the stone has there."""
    face, axes, low, high = courses(shape, some, error)
    places = np.stack([np.where([x, y, True], high, low) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], 1)
    p = np.einsum("nck,nkj->ncj", places, axes)
    a, b, c = (faces[face, k] for k in range(3))
    e1, e2 = position[b] - position[a], position[c] - position[a]
    n = cross(e1, e2)
    n /= (n * n).sum(1)[:, None]
    from_a = p - position[a][:, None]
    s, t = (from_a * cross(e2, n)[:, None]).sum(2), (from_a * cross(n, e1)[:, None]).sum(2)
    at = uv[a][:, None] + s[:, :, None] * (uv[b] - uv[a])[:, None] + t[:, :, None] * (uv[c] - uv[a])[:, None]
    at -= np.rint(at.mean(1, keepdims=True) - 0.5)
    made = np.repeat(rows[a][:, None], 4, 1)
    made[:, :, :6] = np.rint(p / unit).clip(-32767, 32767).astype("<i2").view("u1").reshape(-1, 4, 6)
    made[:, :, 8:12] = (np.rint(at * 256) / 256).astype("<f2").view("u1").reshape(-1, 4, 4)
    if len(face) == len(some):
        # Parts lie far apart along a fourth axis.
        e1, e2 = position[faces[:, 1]] - position[faces[:, 0]], position[faces[:, 2]] - position[faces[:, 0]]
        n = cross(e1, e2)
        front = (n * shape[1][part, 2]).sum(1) > 0.7 * np.linalg.norm(n, axis=1)
        front[face] = True
        known, own = faces[front].reshape(-1), np.repeat(part[front], 3)
        tree = cKDTree(np.c_[position[known], own * 1000.0])
        near = tree.query(np.c_[p.reshape(-1, 3), np.repeat(some, 4) * 1000.0])[1]
        made[:, :, 12:18] = rows[known[near], 12:18].reshape(-1, 4, 6)
    return made[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 20)


def pieces(job):
    """A batch in pieces of about `size` metres, whole connected parts each, and
    every level of each piece: (material, [(rows, faces) per level])."""
    rows, faces, unit, material, size, loose, limb = job
    if not len(faces):
        return []
    position = rows[:, :6].copy().view("<i2") * unit
    uv = rows[:, 8:12].copy().view("<f2").astype("f8")
    weld = np.unique(rows[:, :6].copy().view("<i2"), axis=0, return_inverse=True)[1].reshape(-1)
    part = parts(weld[faces])
    low, high = np.full((part.max() + 1, 3), np.inf), np.full((part.max() + 1, 3), -np.inf)
    for k in range(3):
        np.minimum.at(low, part, position[faces[:, k]])
        np.maximum.at(high, part, position[faces[:, k]])
    # Letters are flat plates of one colour, some centimetres high.
    glyph, thick = np.zeros(len(faces)), np.zeros(part.max() + 1)
    if material == 0:
        shape = extents(position, faces, part)
        extent = np.sort(shape[3] - shape[2], 1)
        if limb is not None:
            np.maximum.at(thick, part, limb)
        glyph = np.where((thick == 0) & (extent[:, 0] < 0.012) & (extent[:, 2] > 0.03) & (extent[:, 2] < 0.6), extent[:, 2].clip(0, 0.15), 0)[part]
    # From some metres on the sides of slabs show in the joints alone. Setts stand
    # farther apart.
    a, b, c = (position[faces[:, k]] for k in range(3))
    normal, tall = cross(b - a, c - a), np.ptp(np.stack([a, b, c])[:, :, 2], 0)
    side = (np.abs(normal[:, 2]) < 0.5 * np.linalg.norm(normal, axis=1)) & (tall < 0.1) & (material == 10)
    place = np.floor((low + high) / 2 / size).astype("i8")
    if loose is not None:
        # Paving with the land below all of it apart from the rest.
        apart = np.zeros(len(place), "i8")
        np.maximum.at(apart, part, loose)
        place = np.c_[place, apart]
    group = np.unique(place, axis=0, return_inverse=True)[1].reshape(-1)[part]
    fixed = None
    if material == 13:
        # The land is one mesh: it is cut, and keeps the vertices of the cuts.
        group = np.unique(np.floor(((a + b + c) / 3 / size)[:, :2]).astype("i8"), axis=0, return_inverse=True)[1].reshape(-1)
        least_of, most_of = np.full(weld.max() + 1, 1 << 30), np.zeros(weld.max() + 1, "i8")
        for k in range(3):
            np.minimum.at(least_of, weld[faces[:, k]], group)
            np.maximum.at(most_of, weld[faces[:, k]], group)
        fixed = (least_of < most_of).astype("u1")[weld]
    filled, depth, least, most = np.zeros((4, part.max() + 1))
    cut = {}
    if 0 < material < 7 or material in (9, 10, 11):
        shape = stones(position, faces, part)
        depth, least, most = shape[5][:, 2], shape[5][:, :2].min(1), shape[5][:, :2].max(1)
        if material < 7:
            filled = shape[4]
        some = (most < 3) & (depth < 0.3) & (shape[4] > 0.6 if material < 7 else np.abs(shape[1][:, 2, 2]) > 0.7)
        cut = {deep: shallow(rows, unit, faces, part, shape, some & (depth > deep), deep) for deep in ((0.03, 0.02) if material < 7 else (0.04, 0.03, 0.02))}
    owner = np.zeros(part.max() + 1, "i8")
    owner[part] = group
    made = []
    for g in range(group.max() + 1):
        mine, letters, sides, limb = faces[group == g], glyph[group == g], side[group == g], thick[part[group == g]]
        plain = (letters == 0) & (limb == 0)
        its = part[group == g]
        levels = []
        for error in ERRORS:
            whole = cut.get(0.02 if error > 0.05 else 0.03 if error > 0.01 else 0.04, rows)
            at = position if whole is rows else whole[:, :6].copy().view("<i2") * unit
            # A stone of a wall is a rectangle from where its depth does not show,
            # and before that keeps its corners.
            flat = (filled > 0.9) & (depth < 2.2 * error)
            stone = (filled > 0.6) & ~flat & (error < 0.1)
            corners = whole[mine.reshape(-1)] if error == 0 else level(whole, at, uv, mine[plain & ~(sides & (error > 0.01)) & ~(flat | stone)[its]], error, material, fixed)
            if error > 0:
                # Letters keep their shape, until they are too small to read and go.
                corners = [corners, rows[mine[error < 0.45 * letters].reshape(-1)]]
                thin = (limb > 0) & (limb < 0.05)
                if thin.any():
                    corners.append(twigs(rows, unit, mine[thin], its[thin], shape, thick, error))
                for size in (0.05, 0.1, 0.2, 0.4):
                    some = (limb >= size) & (limb < size * 2)
                    if some.any():
                        corners.append(level(rows, position, uv, mine[some], min(error, 0.3 * size), material))
                some = np.flatnonzero(flat & (owner == g) & (most > error))
                if len(some):
                    corners.append(rectangles(rows, unit, position, uv, faces, part, shape, some, error))
                for size in (0.05, 0.1, 0.2, 0.4, 0.8):
                    some = (stone & (least >= size) & ((least < size * 2) | (size == 0.8)))[its]
                    if some.any():
                        corners.append(level(whole, at, uv, mine[some], min(error, 0.1 * size), material))
                corners = [c for c in corners if c is not None and len(c)]
                corners = np.concatenate(corners) if corners else None
            if corners is None:
                levels.append((np.zeros((0, 20), "u1"), np.zeros((0, 3), "u4")))
            elif levels and len(corners) // 3 > 0.9 * len(levels[-1][1]):
                levels.append(levels[-1])
            else:
                levels.append(indexed(corners))
        made.append(levels)
    return made
