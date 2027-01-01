# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
"""Make chosen soft areas of an animated character (a hat, a belly, a tail) lag, bulge and settle.

The move itself is left alone. For each soft spot this:

1. fills the area with small boxes, so a thin or leaky mesh still behaves like a solid;
2. holds still everything outside the spot and, for flesh, a firm core around the bones;
3. finds the few bends the area naturally makes when it is shaken (elastic, small movements);
4. shakes it with the move's own acceleration: each bend is one damped spring, stepped exactly,
   so the result does not depend on the frame rate;
5. keeps the movement under a limit, out of the body and above the floor;
6. saves the bends as shape keys (`glb_shapes.py`), so the file plays anywhere shape keys do.

Gravity counts only as far as it differs from the rest pose: the model was made already hanging the way it hangs
standing up, so a spot sags afresh only when the body tilts (bending over, crouching, lying down). Pure numpy and scipy.
Ideas: Kim et al. 2017 (firm core, soft layer, gravity on the soft layer), load-dependent Ritz vectors (Wilson 1982).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy import ndimage
from scipy.linalg import eigh
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

from ..glb_compress import parse_glb
from .glb_shapes import (
    Skinned,
    add_shapes,
    push_and_pull,
    read_accessor,
    skinned_mesh,
)

KINDS = ("flesh", "hanging")
SIZE_RANGE = (0.02, 0.5)        # a spot's radius, as a share of the character's height
FIRMEST_HZ, SOFTEST_HZ = 6.0, 2.0   # wobbles a second at softness 0 and 1
DAMPING = 0.18                  # share of critical for the slowest wobble: a few swings, then still
LIMIT = 0.35                    # furthest a point may move, as a share of the spot's radius
STRAIN_LIMIT = 0.90             # most neighbouring points may part or shear, as a share of rest distance
STRAIN_KNEE = 0.7               # share of STRAIN_LIMIT below which strain easing does nothing
CLEAR_EASE = 0.10               # seconds over which body/floor push-out eases from 0 to 1
CORE = 0.4                      # flesh this near a bone (0 = on it, 1 = at the skin) stays firm
POISSON = 0.4                   # how much it bulges sideways when squashed (0.5 = water)
CELLS_ACROSS = 10               # boxes from a spot's middle to its edge; gaps under two boxes close up
GRID_RANGE = (24, 140)          # boxes over the character's whole height, least and most
OVERLAP = 0.0025                # extra overlap with body or floor allowed, a share of height
SMOOTH = 0.45                   # how widely movement is evened out over the surface, a share of the spot's radius
SETTLE = 0.25                   # seconds over which a one-off move's leftover wobble fades out
CHECKED_POINTS = 3000           # points a spot is checked against the body with
FASTEST_HZ = 10.0               # no bend wobbles faster: a third of 30 frames a second, the most a move can draw
RITZ_STEPS = 3                  # rounds of corrections natural_bends adds to its six pushes
SEAM_BLEND = 5 / 30             # seconds: the shortest loop blend the retargeter makes (LOOP_BLEND_FRAMES at 30 fps)
SEAM_RESTART = 2 / 30           # seconds after a loop's seam over which the stiff move picks up speed again
SEAM_EDGE = 1 / 30              # seconds outside the blend where the straight push across the seam starts
GRAVITY = 9.81                  # metres a second squared; a glTF scene is in metres
CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)])


# ----------------------------------------------------------------------------- spots


@dataclass(frozen=True)
class Spot:
    """One soft area. `at` is a point on the model at rest, in the file's own units."""
    name: str
    at: tuple[float, float, float]
    size: float                 # radius, a share of the character's height
    softness: float = 0.5       # 0 = stiff (no change), 1 = softest
    kind: str = "flesh"         # flesh: firm core round the bones. hanging: moves right through

    @property
    def hertz(self) -> float:
        return FIRMEST_HZ * (SOFTEST_HZ / FIRMEST_HZ) ** self.softness


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def parse_spots(data: Any) -> list[Spot]:
    """Spots from a `{"spots": [...]}` document. ValueError says in plain words what is wrong."""
    rows = data.get("spots") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError('expected {"spots": [...]}')
    spots = []
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict):
            raise ValueError(f"spot {number} is not a set of settings")
        if unknown := set(row) - {"name", "at", "size", "softness", "kind"}:
            raise ValueError(f"spot {number} has settings that don't exist: {', '.join(sorted(unknown))}")
        name = str(row.get("name") or f"spot{number}")
        at, size, softness = row.get("at"), row.get("size"), row.get("softness", 0.5)
        if not isinstance(at, (list, tuple)) or len(at) != 3 or not all(map(_number, at)):
            raise ValueError(f'{name}: "at" must be a point, [x, y, z]')
        if not _number(size) or not SIZE_RANGE[0] <= size <= SIZE_RANGE[1]:
            raise ValueError(f'{name}: "size" must be {SIZE_RANGE[0]} to {SIZE_RANGE[1]} of the height')
        if not _number(softness) or not 0 <= softness <= 1:
            raise ValueError(f'{name}: "softness" must be 0 to 1')
        kind = row.get("kind", "flesh")
        if kind not in KINDS:
            raise ValueError(f'{name}: "kind" must be {" or ".join(KINDS)}')
        spots.append(Spot(name, tuple(map(float, at)), float(size), float(softness), kind))
    if len({s.name for s in spots}) < len(spots):
        raise ValueError("two spots have the same name")
    return spots


# ----------------------------------------------------------------------------- the move


@dataclass
class Poses:
    times: np.ndarray           # (T,), evenly spaced
    skin: np.ndarray            # (T, joints, 4, 4): rest point -> posed point
    heads: np.ndarray           # (joints, 3): where each joint sits at rest
    parents: list[int]          # each joint's parent joint, -1 at the top

    @property
    def dt(self) -> float:
        return float(self.times[1] - self.times[0])


def _rotations(q: np.ndarray) -> np.ndarray:
    x, y, z, w = (q / np.linalg.norm(q, axis=-1, keepdims=True)).T
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]).transpose(2, 0, 1)


def _sampled(times: np.ndarray, keys: np.ndarray, values: np.ndarray, mode: str, turn: bool) -> np.ndarray:
    if mode == "CUBICSPLINE":   # in-tangent, value, out-tangent: the values are near enough
        values = values[1::3]
    if len(keys) == 1:
        return np.repeat(values, len(times), axis=0)
    after = np.clip(np.searchsorted(keys, times + 1e-6, side="right"), 1, len(keys) - 1)
    before = after - 1
    share = np.clip((times - keys[before]) / (keys[after] - keys[before]), 0, 1)[:, None]
    if mode == "STEP":
        share = (share > 1 - 1e-4).astype(float)
    a, b = values[before], values[after]
    if turn:
        b = np.where((a * b).sum(1, keepdims=True) < 0, -b, b)
    return a + share * (b - a)


class StillMove(ValueError):
    """A clip of fewer than three keys (a held pose): nothing to follow, so its soft parts stay still."""

    def __init__(self, times: np.ndarray):
        super().__init__("this file has no move to follow (it needs at least three frames)")
        self.times = times


def sample_poses(document: dict, binary: bytes, skin: int, animation: dict) -> Poses:
    """Every joint's matrix on evenly spaced frames, at the clip's own frame rate. StillMove for a held pose."""
    channels, longest = {}, np.zeros(1)
    for channel in animation["channels"]:
        sampler, target = animation["samplers"][channel["sampler"]], channel["target"]
        if target.get("path") not in ("translation", "rotation", "scale") or "node" not in target:
            continue
        keys = read_accessor(document, binary, sampler["input"])[:, 0].astype(float)
        channels[target["node"], target["path"]] = (
            keys, read_accessor(document, binary, sampler["output"]).astype(float),
            sampler.get("interpolation", "LINEAR"))
        if len(keys) > len(longest):
            longest = keys
    if len(longest) < 3:
        raise StillMove(longest if channels else np.zeros(1))
    first = min(k[0][0] for k in channels.values())
    last = max(k[0][-1] for k in channels.values())
    count = round((last - first) / float(np.median(np.diff(longest)))) + 1
    times = np.linspace(first, last, count)

    nodes = document["nodes"]
    above = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    worlds: dict[int, np.ndarray] = {}

    def world(i: int) -> np.ndarray:
        if i in worlds:
            return worlds[i]
        node, m = nodes[i], np.zeros((count, 4, 4))
        if "matrix" in node:
            m[:] = np.array(node["matrix"], float).reshape(4, 4).T
        else:
            def part(path: str, rest: list[float]) -> np.ndarray:
                if (i, path) in channels:
                    return _sampled(times, *channels[i, path], turn=path == "rotation")
                return np.repeat(np.array([node.get(path, rest)], float), count, axis=0)
            m[:, :3, :3] = _rotations(part("rotation", [0, 0, 0, 1])) * part("scale", [1, 1, 1])[:, None]
            m[:, :3, 3], m[:, 3, 3] = part("translation", [0, 0, 0]), 1
        worlds[i] = world(above[i]) @ m if i in above else m
        return worlds[i]

    joints = document["skins"][skin]["joints"]
    bind, parents = _skeleton(document, binary, skin)
    return Poses(times, np.stack([world(n) for n in joints], axis=1) @ bind,
                 np.linalg.inv(bind)[:, :3, 3], parents)


def _skeleton(document: dict, binary: bytes, skin: int) -> tuple[np.ndarray, list[int]]:
    """(each joint's bind matrix, each joint's parent joint or -1)."""
    nodes, joints = document["nodes"], document["skins"][skin]["joints"]
    above = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    if "inverseBindMatrices" in document["skins"][skin]:
        bind = read_accessor(document, binary, document["skins"][skin]["inverseBindMatrices"])
        bind = bind.astype(float).reshape(-1, 4, 4).transpose(0, 2, 1)
    else:
        bind = np.repeat(np.eye(4)[None], len(joints), axis=0)
    place, parents = {node: j for j, node in enumerate(joints)}, []
    for node in joints:
        up = above.get(node)
        while up is not None and up not in place:
            up = above.get(up)
        parents.append(-1 if up is None else place[up])
    return bind, parents


def travel_per_loop(poses: Poses, height: float) -> np.ndarray:
    """How far a repeating move carries the character each time round; zero if it stays put.

    A player shows the last key and the next round's first at the same moment, so the last key is
    the first pose carried on. Without this, the jump back to the start would read as a huge jolt.
    """
    top = poses.parents.index(-1)
    path = np.einsum("tij,j->ti", poses.skin[:, top, :3], np.r_[poses.heads[top], 1.0])
    moved = path[-1] - path[0]
    moved[1] = 0.0
    return moved if np.linalg.norm(moved) > 0.15 * height else np.zeros(3)


# ----------------------------------------------------------------------------- the soft area


def owners(mesh: Skinned) -> np.ndarray:
    """The joint that moves each point most."""
    return mesh.joints[np.arange(len(mesh.points)), mesh.weights.argmax(1)]


def bone_segments(poses: Poses, mesh: Skinned) -> list[tuple[int, np.ndarray, np.ndarray]]:
    """(joint, from, to) for every bone at rest. An end bone (a head) has no next joint to point
    at, so it reaches to the middle of the skin it moves."""
    owner, out = owners(mesh), []
    for joint, head in enumerate(poses.heads):
        ends = [poses.heads[c] for c, p in enumerate(poses.parents) if p == joint]
        if not ends:
            mine = mesh.points[owner == joint]
            ends = [mine.mean(0)] if len(mine) else [head]
        out += [(joint, head, end) for end in ends]
    return out


def distance_to_segment(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Distance from points (..., 3) to the straight line between a and b."""
    along = b - a
    t = np.clip(((points - a) @ along) / max(float(along @ along), 1e-18), 0, 1)
    return np.linalg.norm(points - a - t[..., None] * along, axis=-1)


def fill_boxes(points: np.ndarray, faces: np.ndarray, low: np.ndarray, h: float, shape: np.ndarray) -> np.ndarray:
    """Which boxes hold the model: its skin, and whatever the skin closes in."""
    filled = np.zeros(shape, bool)
    corners = points[faces]
    longest = np.linalg.norm(corners - np.roll(corners, 1, axis=1), axis=2).max(1)
    steps = np.clip(np.ceil(longest / (0.5 * h)).astype(int), 1, 400)
    for n in np.unique(steps):
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = i + j <= n
        share = np.stack([i[keep], j[keep], n - i[keep] - j[keep]], axis=1) / n
        some, batch = corners[steps == n], max(1, 2_000_000 // len(share))
        for start in range(0, len(some), batch):
            spread = np.einsum("sk,fkc->fsc", share, some[start:start + batch]).reshape(-1, 3)
            filled[tuple(((spread - low) / h).astype(int).T)] = True
    return ndimage.binary_fill_holes(filled)


def _box_stiffness(h: float) -> np.ndarray:
    """Stiffness of one elastic box (24 x 24), corners in CORNERS order."""
    nu = POISSON
    d = np.zeros((6, 6))
    d[:3, :3] = nu
    d[range(3), range(3)] = 1 - nu
    d[range(3, 6), range(3, 6)] = (1 - 2 * nu) / 2
    d /= (1 + nu) * (1 - 2 * nu)
    k = np.zeros((24, 24))
    for s in CORNERS / 3 ** 0.5 + 0.5 * (1 - 1 / 3 ** 0.5):   # the eight Gauss points
        near = np.where(CORNERS, s, 1 - s)
        sign = np.where(CORNERS, 1.0, -1.0)
        grad = np.stack([sign[:, a] * near[:, (a + 1) % 3] * near[:, (a + 2) % 3] for a in range(3)], axis=1) / h
        b = np.zeros((6, 24))
        for i, (x, y, z) in enumerate(grad):
            b[:, 3 * i:3 * i + 3] = [[x, 0, 0], [0, y, 0], [0, 0, z], [y, x, 0], [0, z, y], [z, 0, x]]
        k += b.T @ d @ b * h ** 3 / 8
    return k


@dataclass
class SoftArea:
    """The part of a spot that is free to move, as a small elastic system."""
    nodes: np.ndarray           # (m, 3) free box corners, at rest
    mass: np.ndarray            # (m,)
    stiffness: Any              # sparse (3m, 3m)
    joints: np.ndarray          # (m, k) which joints carry each corner
    weights: np.ndarray         # (m, k)
    vertices: np.ndarray        # (v,) mesh points that can move
    spread: Any                 # sparse (v, m): corner movement -> point movement


def _reach(cells: np.ndarray, number: np.ndarray, middle: np.ndarray, h: float, spot: Spot,
           radius: float) -> tuple[np.ndarray, np.ndarray]:
    """(boxes in the spot, how far out each is, 0..1), measured through the model, not through
    the air: a hand beside the belly is far away."""
    at = np.array(spot.at)
    seed_far, seed = cKDTree(middle).query(at)
    if seed_far > max(radius, 2 * h):
        raise ValueError(f"{spot.name}: this spot is not on the model")
    near = np.flatnonzero(np.linalg.norm(middle - at, axis=1) < radius + 2 * h)
    if seed not in near:
        near = np.append(near, seed)
    local = -np.ones(len(cells) + 1, int)     # the last one stands for "no box there"
    local[near] = np.arange(len(near))
    rows, cols, far = [], [], []
    for step in np.argwhere(np.ones((3, 3, 3))) - 1:
        if tuple(step) <= (0, 0, 0):
            continue
        other = local[number[tuple((cells[near] + step).T)]]
        ok = np.flatnonzero(other >= 0)
        rows.append(ok)
        cols.append(other[ok])
        far.append(np.full(len(ok), h * np.linalg.norm(step)))
    graph = sp.csr_matrix((np.concatenate(far), (np.concatenate(rows), np.concatenate(cols))), shape=(len(near),) * 2)
    away = seed_far + dijkstra(graph, directed=False, indices=local[seed])
    return near[away < radius], away[away < radius] / radius


def soft_area(mesh: Skinned, segments: list, spot: Spot, height: float) -> SoftArea:
    radius = spot.size * height
    h = float(np.clip(radius / CELLS_ACROSS, height / GRID_RANGE[1], height / GRID_RANGE[0]))
    low = mesh.points.min(0) - 1.5 * h
    shape = np.ceil((mesh.points.max(0) - low) / h).astype(int) + 2
    cells = np.argwhere(fill_boxes(mesh.points, mesh.faces, low, h, shape))
    number = np.full(shape, -1)
    number[tuple(cells.T)] = np.arange(len(cells))
    soft, share = _reach(cells, number, low + (cells + 0.5) * h, h, spot, radius)

    # Corners: free only where every box around them is soft, so nothing outside ever moves.
    grid = shape + 1

    def flat(corners: np.ndarray) -> np.ndarray:
        return np.ravel_multi_index(tuple(corners.reshape(-1, 3).T), grid)

    ids, inverse = np.unique(flat(cells[soft][:, None] + CORNERS), return_inverse=True)
    elements = inverse.reshape(-1, 8)
    everywhere = np.bincount(flat(cells[:, None] + CORNERS), minlength=int(np.prod(grid)))
    free = np.bincount(elements.ravel(), minlength=len(ids)) == everywhere[ids]
    nodes = low + np.array(np.unravel_index(ids, grid)).T * h
    if free.all():
        raise ValueError(f"{spot.name}: this spot covers a whole separate piece, so nothing holds it. Make it smaller")
    if spot.kind == "flesh":
        bone = np.min([distance_to_segment(nodes, a, b) for _, a, b in segments], axis=0)
        skin = cKDTree(mesh.points).query(nodes)[0]
        free &= bone / np.maximum(bone + skin, 1e-12) > CORE
    if free.sum() < 8:
        raise ValueError(f"{spot.name}: this spot is too small or too close to a bone to move. "
                         'Make it bigger, or use "hanging"')

    # Stiffer towards the edge, so the movement fades out instead of creasing.
    firm = 1.0 / (0.05 + (1 - share ** 2) ** 2)
    slot = np.full(len(ids), -1)
    slot[free] = np.arange(free.sum())
    dof = (slot[elements][:, :, None] * 3 + np.arange(3)).reshape(-1, 24)
    moves = np.repeat(slot[elements] >= 0, 3, axis=1)
    keep = np.repeat(moves, 24, axis=1) & np.tile(moves, (1, 24))
    values = firm[:, None] * _box_stiffness(h).ravel()[None]
    size = 3 * int(free.sum())
    stiffness = sp.csc_matrix((values[keep], (np.repeat(dof, 24, axis=1)[keep], np.tile(dof, (1, 24))[keep])),
                              shape=(size, size))
    mass = np.bincount(elements.ravel(), minlength=len(ids))[free] * h ** 3 / 8

    # Which mesh points sit in the soft boxes, and how the corners carry them.
    place = (mesh.points - low) / h
    cell = place.astype(int)
    vertices = np.flatnonzero(np.isin(number[tuple(cell.T)], soft))
    inside = (place - cell)[vertices][:, None]
    amount = np.where(CORNERS, inside, 1 - inside).prod(2)
    column = slot[np.searchsorted(ids, flat(cell[vertices][:, None] + CORNERS))].reshape(-1, 8)
    ok = column >= 0
    spread = sp.csr_matrix((amount[ok], (np.nonzero(ok)[0], column[ok])), shape=(len(vertices), int(free.sum())))
    moving = np.flatnonzero(np.asarray(spread.sum(1)).ravel() > 0)
    if not len(moving):
        raise ValueError(f"{spot.name}: no part of the model's surface is inside this spot")

    # Corners follow the same bones as the skin near them, taken from the soft boxes only.
    count = min(4, len(vertices))
    d, nearest = cKDTree(mesh.points[vertices]).query(nodes[free], k=count)
    d, nearest = d.reshape(-1, count), nearest.reshape(-1, count)
    pull = 1 / (d + 1e-3 * h)
    pull /= pull.sum(1, keepdims=True)
    return SoftArea(nodes[free], mass, stiffness,
                    mesh.joints[vertices[nearest]].reshape(len(nearest), -1),
                    (mesh.weights[vertices[nearest]] * pull[..., None]).reshape(len(nearest), -1),
                    vertices[moving], spread[moving])


def natural_bends(area: SoftArea, hertz: float, steps: int = RITZ_STEPS,
                  fastest: float | None = FASTEST_HZ) -> tuple[np.ndarray, np.ndarray]:
    """(speeds in radians a second (b,), bends (3m, b)): how the area answers a shake.

    The body shakes a spot in two ways: it slides it (the same push everywhere) and it turns it
    (a push that grows with the distance from the turn, as when the hips roll under a belly).
    The first six bends are how the area leans under those six pushes; each further step adds the
    next six corrections. They depend on the spot alone, never on the move, so every move of a
    character shares them. The slowest is set to `hertz`; the rest keep their ratio to it. Bends
    faster than `fastest` (wobbles a second) are left out: a move drawn at 30 frames a second
    cannot show them, so they would only flicker. `fastest=None` keeps every bend.
    """
    mass = np.repeat(area.mass, 3)
    root = np.sqrt(mass)[:, None]
    solve = splu(area.stiffness.tocsc()).solve
    arm = area.nodes - (area.nodes * area.mass[:, None]).sum(0) / area.mass.sum()
    slides = np.tile(np.eye(3), (len(area.mass), 1))
    turns = np.stack([np.cross(axis, arm).ravel() for axis in np.eye(3)], axis=1)
    block, base = np.hstack([slides, turns]), np.zeros((len(mass), 0))
    for _ in range(steps):
        block = solve(mass[:, None] * block)
        block /= np.linalg.norm(root * block, axis=0)
        base = np.linalg.qr(np.hstack([base, root * block]))[0]   # even lengths, square to each other
        block = base[:, -6:] / root
    base = base / root
    reduced = base.T @ (area.stiffness @ base)
    values, turn = eigh((reduced + reduced.T) / 2)
    speeds = 2 * np.pi * hertz * np.sqrt(values / values[0])
    if fastest is not None:
        slow = speeds <= 2 * np.pi * fastest * (1 + 1e-9)
        speeds, turn = speeds[slow], turn[:, slow]
    bends = base @ turn
    bends *= np.sign(bends[np.abs(bends).argmax(0), np.arange(bends.shape[1])])   # same way round every run
    return speeds, bends


# ----------------------------------------------------------------------------- shaking it


def shake(area: SoftArea, bends: np.ndarray, poses: Poses, period: int | None, travel: np.ndarray,
          gravity: float = GRAVITY) -> tuple[np.ndarray, np.ndarray]:
    """(force on each bend on every frame, the part of it that is gravity): the body's acceleration felt from inside
    it, plus gravity's change from the rest pose, where the model already hangs (so a spot standing upright feels
    none of it)."""
    frames, home = len(poses.times), np.c_[area.nodes, np.ones(len(area.nodes))]
    path = np.empty((frames, len(area.nodes), 3))
    for t in range(frames):
        carried = np.einsum("nk,nkij->nij", area.weights, poses.skin[t][area.joints][:, :, :3])
        path[t] = np.einsum("nij,nj->ni", carried, home)
    pull = np.empty_like(path)
    if period:
        ahead = np.concatenate([path[1:period], path[:1] + travel])
        behind = np.concatenate([path[period - 1:period] - travel, path[:period - 1]])
        pull[:period] = ahead - 2 * path[:period] + behind
        pull[period:] = pull[:frames - period]
    else:
        pull[1:-1] = path[2:] - 2 * path[1:-1] + path[:-2]
        pull[0], pull[-1] = pull[1], pull[-2]
    pull /= poses.dt ** 2
    heavy, force = bends * np.repeat(area.mass, 3)[:, None], np.empty((frames, bends.shape[1]))
    weight, down = np.empty_like(force), np.array([0.0, -gravity, 0.0])
    for t in range(frames):
        carried = np.einsum("nk,nkij->nij", area.weights, poses.skin[t][area.joints][:, :, :3, :3])
        scale = np.maximum(np.einsum("nij,nij->n", carried, carried) / 3, 1e-12)[:, None]
        felt = -np.einsum("nij,ni->nj", carried, pull[t]) / scale
        # Gravity turned into the spot's own rest frame, less the gravity it already hangs under at rest.
        sag = np.einsum("nij,i->nj", carried, down) / scale - down / np.sqrt(scale)
        weight[t] = sag.ravel() @ heavy
        force[t] = felt.ravel() @ heavy + weight[t]
    return (smooth_seam(force, period, poses.dt) if period else force), weight


def smooth_seam(force: np.ndarray, period: int, dt: float) -> np.ndarray:
    """The push drawn straight across a loop's seam: over the retargeter's shortest blend and the
    moment after it, as long in time at every frame rate (at least a frame each side). The line
    runs from the push SEAM_EDGE before the blend to the push SEAM_RESTART after the seam.

    The retargeter closes a loop by easing its last frames onto the first pose, and that ease ends
    at rest: the stiff move slows to a stop at the seam and restarts at full speed on the first
    frame. Both are in how the loop was closed, not in the move, so the flesh should not answer
    them. A push that runs straight through is kept; nothing else changes.
    """
    if period * dt < 3 * SEAM_BLEND * (1 - 1e-9):
        return force
    lead, restart = max(2, round((SEAM_BLEND + SEAM_EDGE) / dt)), max(1, round(SEAM_RESTART / dt))
    frames = [*range(period - lead + 1, period), *range(restart)]
    out = force.copy()
    before, after = force[period - lead], force[restart]
    for share, frame in enumerate(frames, start=1):
        out[frame] = before + (after - before) * share / (len(frames) + 1)
    out[period:] = out[:len(force) - period]
    return out


def bounded_spring_response(force: np.ndarray, speeds: np.ndarray, scale: np.ndarray, dt: float,
                            damping: float = DAMPING, period: int | None = None,
                            start: np.ndarray | None = None) -> np.ndarray:
    """Damped modal springs in limit-scaled coordinates (`u = q * scale`, where `||u|| ~ 1` is the
    spot's limit). Each spring is damped in proportion to its speed, as flesh is. Absorbs excess energy
    near the limit and caps single-frame force spikes so very soft spots do not store 10x energy
    and slam from one limit to the other in a single frame. start: where a one-off move begins, at rest (in
    the same coordinates); zero when not given.
    """
    frames, modes = force.shape
    f_norm = force * scale[None, :]
    w0 = float(speeds.min())
    w2 = speeds * speeds
    c = 2.0 * damping * speeds * (speeds / w0)
    sub = max(4, math.ceil(dt * 240.0))     # fixed physical substep <= 1/240 s (frame-rate independent)
    h, last = dt / sub, frames - 1
    f_cap, v_lim = 4.0, 1.5 * w0

    def step_frame(u: np.ndarray, v: np.ndarray, f0: np.ndarray, f1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        for s in range(sub):
            f = f0 + ((s + 0.5) / sub) * (f1 - f0)
            f_ratio = float(np.linalg.norm(f / w2))
            if f_ratio > f_cap:
                f = f * (f_cap * math.tanh(f_ratio / f_cap) / f_ratio)
            r = float(np.linalg.norm(u))
            extra_c = 2.0 * w0 * ((r - 0.5) / 0.5) ** 2 if r > 0.5 else 0.0
            v = v + h * (f - w2 * u - (c + extra_c) * v)
            v_norm = float(np.linalg.norm(v))
            if v_norm > v_lim:
                v = v * (v_lim / v_norm)
            u = u + h * v
            r_new = float(np.linalg.norm(u))
            if r_new > 1.2:
                axis = u / r_new
                u = axis * 1.2
                outward = float(np.dot(v, axis))
                if outward > 0:
                    v = v - outward * axis
        return u, v

    u, v = np.zeros(modes), np.zeros(modes)
    if start is not None and not period:
        u = np.array(start, float)
    if period:
        for _ in range(12):
            u0, v0 = u.copy(), v.copy()
            for k in range(period):
                u, v = step_frame(u, v, f_norm[k], f_norm[(k + 1) % period])
            if np.linalg.norm(u - u0) < 1e-5 and np.linalg.norm(v - v0) / w0 < 1e-5:
                break
    out = np.empty_like(f_norm)
    for k in range(frames):
        out[k] = u
        nxt = (k + 1) % period if period else min(k + 1, last)
        u, v = step_frame(u, v, f_norm[k], f_norm[nxt])
    return out


def settled(sag: np.ndarray) -> np.ndarray:
    """Where `bounded_spring_response` comes to rest under each frame's steady load `sag` (f * scale / w^2, rows):
    the same force cap and the same 1.2 bound, so a move that starts or ends under a heavy load holds still."""
    out = np.array(sag, float)
    r = np.linalg.norm(out, axis=-1, keepdims=True)
    out = np.where(r > 4.0, out * 4.0 * np.tanh(r / 4.0) / np.maximum(r, 1e-12), out)
    r = np.linalg.norm(out, axis=-1, keepdims=True)
    return np.where(r > 1.2, out * 1.2 / np.maximum(r, 1e-12), out)


def furthest(strengths: np.ndarray, shapes: np.ndarray) -> np.ndarray:
    """The largest movement of any point on each frame."""
    return np.array([np.linalg.norm(np.tensordot(row, shapes, 1), axis=1).max() for row in strengths])


def even_out(points: np.ndarray, faces: np.ndarray, moved: np.ndarray, vertices: np.ndarray, joints: np.ndarray,
             weights: np.ndarray, away: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """(movement (b, v, 3), the v points it belongs to): each bend averaged over the surface about every point
    (bell-shaped, SMOOTH of the spot's radius wide), so a moving part fades into a held one instead of stopping in a
    crease, and pieces that only lie on one another (a trim on a bib) or meet at a texture seam move together.

    A point counts as far as its skin (`joints`, `weights`) hangs on the bones that carry the area: a hand resting
    by a belly neither moves nor holds it. The movement fades from the spot's radius to (1 + SMOOTH) radius (`away`:
    each point's distance from the spot's middle), so there is no step at that edge either."""
    reach = SMOOTH * radius
    if reach <= 0 or not len(vertices):
        return moved, vertices
    share = np.bincount(joints[vertices].ravel(), weights[vertices].ravel()) / len(vertices)
    ours = np.clip(2 * (weights * np.isin(joints, np.flatnonzero(share >= 0.05))).sum(1), 0, 1)    # half is enough
    moving = np.zeros(len(points), bool)
    moving[vertices] = True
    gap = cKDTree(points[vertices]).query(points, distance_upper_bound=2 * reach)[0]
    # A held point joins if it lies on the moving surface (a trim), or the surface runs from one to the other: not
    # something that is only near through the air, such as a hand.
    near = np.isfinite(gap)
    edges = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = edges[near[edges].all(1)]
    _, place = np.unique(np.round(points, 6), axis=0, return_inverse=True)     # a texture seam joins, too
    edges = place.ravel()[edges]
    count = int(place.max()) + 1
    _, piece = connected_components(sp.csr_matrix((np.ones(len(edges)), edges.T), shape=(count, count)), directed=False)
    piece = piece[place.ravel()]
    close = near & ((gap < reach / 4) | np.isin(piece, piece[vertices]))
    targets = np.flatnonzero((moving | (close & (ours > 0))) & (away < radius + reach))
    # The surface is averaged by area, gathered into little cells: the work then does not grow with the mesh's detail.
    area = np.full(len(points), 1e-12)
    if len(faces):
        a, b, c = points[faces].transpose(1, 0, 2)
        np.add.at(area, faces.ravel(), np.repeat(np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6, 3))
    area *= np.where(moving, 1.0, ours)
    source = np.flatnonzero((moving | (ours > 0)) & (away < radius + 3 * reach))
    _, cell = np.unique(np.floor(points[source] / (reach / 4)).astype(np.int64), axis=0, return_inverse=True)
    cell = cell.ravel()
    gather = sp.csr_matrix((area[source], (cell, source)), shape=(int(cell.max()) + 1, len(points)))
    total = np.asarray(gather.sum(1)).ravel()
    gather = sp.diags(1 / total) @ gather
    pairs = cKDTree(points[targets]).sparse_distance_matrix(cKDTree(gather @ points), 2 * reach, output_type="coo_matrix")
    weight = sp.csr_matrix((np.exp(-0.5 * (pairs.data / reach) ** 2) * total[pairs.col], (pairs.row, pairs.col)),
                           shape=(len(targets), len(total)))
    weight = sp.diags(1 / np.maximum(np.asarray(weight.sum(1)).ravel(), 1e-30)) @ weight
    def ease(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, 0, 1)
        return x * x * (3 - 2 * x)

    fade = ease((radius + reach - away[targets]) / reach) * ease(2 - np.minimum(gap[targets], 2 * reach) / reach)
    fade *= ours[targets]
    field = np.zeros((len(points), 3 * len(moved)))
    field[vertices] = moved.transpose(1, 0, 2).reshape(len(vertices), -1)
    out = (weight @ (gather @ field)) * fade[:, None]
    return out.reshape(len(targets), len(moved), 3).transpose(1, 0, 2), targets


def _spot_edges(mesh: Skinned, vertices: np.ndarray, height: float) -> tuple[np.ndarray, np.ndarray]:
    """(local edge pairs (e, 2), rest lengths (e,)) for non-tiny mesh edges inside `vertices`.
    Edges with one endpoint outside `vertices` map that endpoint to -1 (zero movement)."""
    if not len(mesh.faces):
        return np.zeros((0, 2), int), np.zeros(0)
    index = np.full(len(mesh.points), -1, int)
    index[vertices] = np.arange(len(vertices))
    all_edges = np.vstack([mesh.faces[:, [0, 1]], mesh.faces[:, [1, 2]], mesh.faces[:, [2, 0]]])
    local = index[all_edges]
    touch = (local[:, 0] >= 0) | (local[:, 1] >= 0)
    all_edges, local = all_edges[touch], local[touch]
    lengths = np.linalg.norm(mesh.points[all_edges[:, 0]] - mesh.points[all_edges[:, 1]], axis=1)
    keep = lengths > 0.002 * height
    return local[keep], lengths[keep]


def hold_to_limit(strengths: np.ndarray, shapes: np.ndarray, limit: float,
                  edges: np.ndarray | None = None, edge_lengths: np.ndarray | None = None) -> np.ndarray:
    """Ease each frame down so no point moves further than `limit`, no strength passes 1, and (when
    mesh edges are given) no edge creases past `STRAIN_LIMIT`. Small movements barely change."""
    peak = np.maximum(np.abs(strengths).max(1), furthest(strengths, shapes) / limit)
    out = strengths * (np.tanh(peak) / np.maximum(peak, 1e-12))[:, None]
    if edges is None or edge_lengths is None or not len(edges):
        return out
    padded = np.concatenate([shapes, np.zeros((shapes.shape[0], 1, 3))], axis=1)
    delta = (padded[:, edges[:, 0]] - padded[:, edges[:, 1]]) / edge_lengths[None, :, None]
    strain = np.array([np.linalg.norm(np.tensordot(row, delta, 1), axis=1).max() for row in out])
    s = strain / STRAIN_LIMIT
    over = s > STRAIN_KNEE
    if not over.any():
        return out
    taper = STRAIN_KNEE + (1.0 - STRAIN_KNEE) * np.tanh((s[over] - STRAIN_KNEE) / (1.0 - STRAIN_KNEE))
    out = out.copy()
    out[over] *= (taper / s[over])[:, None]
    return out


def body_capsules(mesh: Skinned, segments: list) -> list[tuple[int, np.ndarray, np.ndarray, float]]:
    """(joint, from, to, thickness): a round outline of each bone's own skin, on the slim side."""
    owner, out = owners(mesh), []
    for joint, a, b in segments:
        mine = mesh.points[owner == joint]
        if len(mine) >= 8:
            out.append((joint, a, b, float(np.percentile(distance_to_segment(mine, a, b), 50))))
    return out


def overlaps(points: np.ndarray, joints: np.ndarray, weights: np.ndarray, pose: np.ndarray,
             capsules: list, floor: float) -> np.ndarray:
    """How deep each point, once posed, sits in the floor and each capsule: (points, 1 + capsules)."""
    carried = np.einsum("nk,nkij->nij", weights, pose[joints][:, :, :3])
    at = np.einsum("nij,nj->ni", carried[:, :, :3], points) + carried[:, :, 3]
    out = [floor - at[:, 1]]
    for joint, a, b, thick in capsules:
        turn, shift = pose[joint, :3, :3], pose[joint, :3, 3]
        size = np.cbrt(max(np.linalg.det(turn), 1e-18))
        out.append(thick * size - distance_to_segment(at, turn @ a + shift, turn @ b + shift))
    return np.maximum(np.stack(out, axis=1), 0)


def keep_clear(strengths: np.ndarray, shapes: np.ndarray, mesh: Skinned, vertices: np.ndarray, poses: Poses,
               capsules: list, floor: float, allowed: float, period: int | None) -> tuple[np.ndarray, int]:
    """(strengths eased down wherever they push the area deeper into the body or floor, frames eased)."""
    step = max(1, math.ceil(len(vertices) / CHECKED_POINTS))
    mine, bends = vertices[::step], shapes[:, ::step]
    joints, weights, rest = mesh.joints[mine], mesh.weights[mine], mesh.points[mine]
    room = np.ones(len(strengths))
    for t, row in enumerate(strengths):
        moved, pose = np.tensordot(row, bends, 1), poses.skin[t]
        before = overlaps(rest, joints, weights, pose, capsules, floor)
        extra = overlaps(rest + moved, joints, weights, pose, capsules, floor) - before
        hit = np.flatnonzero(extra.max(1) > allowed)
        # Along a straight move the distance to a capsule dips once at most, so every share
        # below the first bad one is good: look upwards for it.
        for share in np.linspace(0, 1, 17)[1:] if len(hit) else []:
            extra = overlaps(rest[hit] + share * moved[hit], joints[hit], weights[hit], pose, capsules, floor)
            if (extra - before[hit]).max() > allowed:
                room[t] = share - 1 / 16
                break
    if room.min() == 1:
        return strengths, 0
    # Ease in and out at a fixed rate in seconds, never above what a frame has room for.
    step_rate = poses.dt / CLEAR_EASE
    cycle = room[:period].copy() if period else room.copy()
    n = len(cycle)
    for _ in range(2 if period else 1):
        for i in range(n):
            prev = cycle[(i - 1) % n] if period else (cycle[i - 1] if i > 0 else cycle[0])
            cycle[i] = min(cycle[i], prev + step_rate)
        for i in range(n - 1, -1, -1):
            nxt = cycle[(i + 1) % n] if period else (cycle[i + 1] if i < n - 1 else cycle[-1])
            cycle[i] = min(cycle[i], nxt + step_rate)
    eased = np.concatenate([cycle, cycle[:len(room) - period]]) if period else cycle
    return strengths * eased[:, None], int((room < 1).sum())


# ----------------------------------------------------------------------------- all of it


def add_soft_motion(glb: bytes, spots: list[Spot], *, loop: bool | Collection[str] = False, amount: float = 1.0,
                    settle: float = SETTLE, check: Callable[[], None] | None = None) -> tuple[bytes, dict[str, Any]]:
    """(the animated GLB with its soft spots moving, a report).

    loop: the move repeats, so its wobble must too: True for every move, or the names of the moves that repeat
    (the clip sidecar's loop flags). amount: 0 = none, 1 = full. settle: seconds
    over which a one-off move's leftover wobble fades, so it ends on its own last pose.
    With nothing to do (no spots, all stiff, amount 0) the same bytes come back.
    check: called before each spot and each move; raising from it stops the bake (the caller's time limit).
    """
    check = check or (lambda: None)
    if not 0 <= amount <= 2:
        raise ValueError("amount must be 0 to 2")
    if settle < 0:
        raise ValueError("settle can't be negative")
    active = [s for s in spots if s.softness > 0] if amount > 0 else []
    report: dict[str, Any] = {"loop": loop if isinstance(loop, bool) else sorted(loop), "amount": amount, "spots": [],
                              "added_bytes": 0}
    if not active:
        return glb, report
    document, binary = parse_glb(glb)
    mesh = skinned_mesh(document, binary)
    if not document.get("animations"):
        raise ValueError("this model has no move yet: animate it first")
    height = float(np.ptp(mesh.points[:, 1]))
    # A held pose (the one-key neutral pose beside the moves) gets no wobble; the rest are solved.
    clips, still, loops = [], {}, []
    for i, a in enumerate(document["animations"]):
        try:
            clips.append(sample_poses(document, binary, mesh.skin, a))
            loops.append(loop if isinstance(loop, bool) else a.get("name") in loop)
        except StillMove as e:
            still[i] = e.times
    if not clips:
        raise ValueError("this file has no move to follow (it needs at least three frames)")
    segments, owner = bone_segments(clips[0], mesh), owners(mesh)
    capsules = body_capsules(mesh, segments)

    names, shapes, strengths = [], [], [[] for _ in clips]
    for spot in active:
        check()
        area = soft_area(mesh, segments, spot, height)
        speeds, bends = natural_bends(area, spot.hertz)
        limit = LIMIT * spot.size * height
        moved = np.stack([area.spread @ b.reshape(-1, 3) for b in bends.T])
        moved, vertices = even_out(mesh.points, mesh.faces, moved, area.vertices, mesh.joints, mesh.weights,
                                   np.linalg.norm(mesh.points - spot.at, axis=1), spot.size * height)
        size = np.linalg.norm(moved, axis=2).max(1)
        moved *= (limit / size)[:, None, None]     # strength 1 = as far as this spot may go
        full = np.zeros((len(moved), len(mesh.points), 3))
        full[:, vertices] = moved
        shapes.append(full)
        names += [f"{spot.name}_{i + 1}" for i in range(len(moved))]
        joints, counts = np.unique(owner[vertices], return_counts=True)
        own = set(joints[counts >= 0.05 * len(vertices)].tolist())
        others = [c for c in capsules if c[0] not in own]
        spot_edges, spot_lengths = _spot_edges(mesh, vertices, height)
        line = {"name": spot.name, "wobbles_per_second": round(spot.hertz, 2), "points": len(vertices),
                "moves": []}
        for clip, poses in enumerate(clips):
            check()
            frames, looped = len(poses.times), loops[clip]
            # A player (glTF, three.js LoopRepeat) plays a loop from the first key to the last and
            # goes on from the first at once, so it repeats every frames - 1 steps and shows the
            # last key at the same moment as the next round's first. The retargeter eases the last
            # key onto the first pose but stops just short of it, so the two differ a little: that
            # small step is the stiff move's own. The soft part repeats with the player and its
            # last key is set to its first, so it meets itself at the restart.
            period = frames - 1 if looped else None
            scale = float(np.cbrt(np.linalg.det(poses.skin[0, 0, :3, :3])))   # file units -> scene units
            travel = travel_per_loop(poses, height * scale) if looped else np.zeros(3)
            force, weight = shake(area, bends, poses, period, travel)
            scaled = amount * size / limit
            # A one-off move starts and ends sagged as its first and last poses hang (lying down, sideways),
            # so a move that begins or ends tilted has no jolt there.
            sag = settled((weight * scaled) / speeds ** 2)
            q = hold_to_limit(bounded_spring_response(force, speeds, scaled, poses.dt, period=period, start=sag[0]),
                              moved, limit, edges=spot_edges, edge_lengths=spot_lengths)
            rest = hold_to_limit(sag[-1:], moved, limit, edges=spot_edges, edge_lengths=spot_lengths)[0]
            leftover = furthest(q[-1:] - rest, moved)[0]
            if not looped and settle > 0:
                left = np.clip((poses.times[-1] - poses.times) / settle, 0, 1)
                q = rest + (q - rest) * (left * left * (3 - 2 * left))[:, None]
            q, eased = keep_clear(q, moved, mesh, vertices, poses, others,
                                  float(mesh.points[:, 1].min()) * scale, OVERLAP * height * scale, period)
            if period:
                q[period:] = q[:frames - period]
            strengths[clip].append(q)
            line["moves"].append({
                "peak_percent_of_height": round(100 * float(furthest(q, moved).max()) / height, 2),
                "frames_eased_off_body": eased,
                "leftover_wobble_percent": 0.0 if looped else round(100 * float(leftover) / height, 2)})
        report["spots"].append(line)

    both, signed = push_and_pull(np.concatenate(shapes), [np.hstack(s) for s in strengths])
    moving, per_animation = iter(zip(clips, signed, strict=True)), []
    for i in range(len(document["animations"])):
        if i in still:      # a held pose keeps every shape key at rest
            per_animation.append((still[i], np.zeros((len(still[i]), 2 * len(names)))))
        else:
            poses, s = next(moving)
            per_animation.append((poses.times, np.clip(s, 0, 1)))
    out = add_shapes(glb, [n + way for n in names for way in ("a", "b")], both, per_animation)
    report["added_bytes"] = len(out) - len(glb)
    return out, report
