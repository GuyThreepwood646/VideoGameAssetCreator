"""Blender headless: moving parts on an object with no skeleton (WP-29): lids, doors, wheels, drawers.

Everything above main() is plain numpy so the backend tests can run it without Blender.

Finding a piece. The 3D build welds a lid at its hinge and a wheel into its arch, so a part is never its own island:
it has to be found on one closed surface. The person's points (up to 8 per part, in the rig GLB's glTF frame) are
the part's seeds. Two fronts spread over the welded surface at once: one from the seeds, one from the far side of the
object (the vertices furthest from the seeds over the surface, FAR_SHARE of them). Each step costs its length, plus a
toll for stepping onto a vertex in a crease (a concave edge, where the next face lies behind this one): CREASE_TOLL
times the asset's size times the crease's sharpness squared (its angle over a right angle, at most 1). Each vertex
goes to the front that reaches it cheaper, so the two meet in the crease that separates the part from the body (the
hinge strip of a lid, the arch round a tyre), and a groove inside the part (a band on a lid, a recessed hub) costs
the far front even more to reach. Seeds that land in separate pieces give separate pieces (four wheels). One point
on a chest's lid finds it (measured in bakeoff/wp29/trial, crease tolls 2 to 20 all pass).

A vehicle's rolling wheels are found as cylinders (wheelfit.py). Any other turning part (spin) is found by its shape (spin_piece): every normal of a surface of revolution meets its
axis, so the axis comes from the normals near the seed, and the piece is the cylinder the tread spans round it.
"""
import heapq
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hollow  # noqa: E402
import wheelfit  # noqa: E402

CREASE_TOLL = 5.0  # times the asset's size, for a right-angle crease (2 to 20 passed the trial: bakeoff/wp29/trial)
FAR_SHARE = 0.3  # share of the surface, furthest from the seeds, that the far front starts from
WELD = 1e-5  # metres: seam copies closer than this are one surface point
MIN_WHEEL = 8  # a rolling wheel is already measured by its surface: a plain box-like one has few points
MIN_PIECE = 12  # a found piece with fewer welded points is dropped
# Turning parts (spin_piece).
BALLS = (0.03, 0.06, 0.1, 0.15, 0.22, 0.3)  # first guesses: the surface within these shares of the asset's size from the seed
MISFIT = 3.0  # a piece point whose normal misses the axis counts this many times against the cylinder
MERIDIAN_SIN = 0.25  # a normal meets the axis when it is within about 15 degrees of the plane through the axis
TREAD_DOT = 0.8  # a tread point faces out from the axis within about 37 degrees
LEVEL_SIN = 0.17  # an axis within about 10 degrees of level
WIDTH = 1.2  # a wheel is at most this share of its radius wide, from the seed
SIDE = 0.09  # this share of the radius beyond the tread, each side (0.08 to 0.1 measured: bakeoff/wp29/trial)
BAND = 0.08  # the tread lies within this share of the radius
RIM = 0.03  # the cylinder reaches this share past the radius
ROUND_CELL = 0.05  # round_trim: the wheel's profile (distance from the axis, place along it) in cells this share of the radius
ROUND_BINS = 24  # round_trim: the turn in this many slices
ROUND_SHARE = 0.5  # round_trim: a profile cell with points in fewer than this share of the slices is not round
# Parts found with no points placed (auto_seeds).
HOUGH_CELL = 0.01  # a wheel's centre is voted for on a grid of cells this share of the asset's size
WHEEL_MIN, WHEEL_MAX = 0.04, 0.35  # a wheel's radius, as shares of the asset's size
HOUGH_FLAT = 0.25  # a tread point's normal is within about 15 degrees of square to the axle
HOUGH_SHARE = 0.01  # a circle needs at least this share of the surface's points (and 25) voting for its centre
CIRCLE_BAND = 0.06  # a point is on the circle within this share of its radius
CIRCLE_OUTER = 0.2  # a tyre rounder at its middle than at its sides reaches out to this share beyond the commonest radius
CIRCLE_INNER = 0.5  # a tyre's rounded flank reaches in to this share of its radius
CIRCLE_BINS = 24  # the circle is round when this many slices of the turn ...
CIRCLE_COVER = 0.75  # ... have this share of them holding a point
WHEEL_SHARE = 0.5  # a wheel is less than this share of the surface (a round body is not a wheel)
SEAM_BIN = 0.01  # lid seam: the height the weld ring sits at is found in bins of this share of the asset's size
SEAM_SHARE = 0.3  # a seam is a ring with at least this share of its points at one height
SEAM_TOL = 0.02  # the lid takes everything above the seam height plus this share of the asset's size, and keeps what it had
LID_MIN, LID_MAX = 0.1, 0.65  # a lid is between these shares of the surface
TOP_SHARE = 0.01  # the lid's seed is the middle of the highest points: this share of the surface


def weld(co, tol=WELD):
    """-> (index of each vertex's welded point, welded positions). Seam copies (UV and normal splits) share a point."""
    co = np.asarray(co, dtype=float).reshape(-1, 3)
    keys = np.round(co / tol).astype(np.int64)
    _, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    return inverse.reshape(-1), co[first]


def surface_graph(wco, wfaces):
    """Welded edges, their lengths and each welded point's crease sharpness (0 flat or convex, 1 a right angle or
    sharper). wfaces: (F, 3) welded indices; faces that collapsed in the weld are skipped."""
    f = np.asarray(wfaces, dtype=int)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    a, b, c = wco[f[:, 0]], wco[f[:, 1]], wco[f[:, 2]]
    fn = np.cross(b - a, c - a)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1), 1e-12)[:, None]
    fc = (a + b + c) / 3.0
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    fid = np.tile(np.arange(len(f)), 3)
    e = np.sort(e, axis=1)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, fid = e[order], fid[order]
    same = np.all(e[1:] == e[:-1], axis=1)
    sharp = np.zeros(len(wco))
    # an edge shared by exactly two faces: concave when either face's centre lies in front of the other face
    pair = np.where(same)[0]
    f1, f2 = fid[pair], fid[pair + 1]
    concave = (np.einsum("ij,ij->i", fn[f1], fc[f2] - fc[f1]) > 1e-9) | (np.einsum("ij,ij->i", fn[f2], fc[f1] - fc[f2]) > 1e-9)
    ang = np.arccos(np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1.0, 1.0))
    s = np.where(concave, np.minimum(ang / (np.pi / 2), 1.0), 0.0)
    for k in (0, 1):
        np.maximum.at(sharp, e[pair, k], s)
    edges = np.unique(e, axis=0)
    length = np.linalg.norm(wco[edges[:, 0]] - wco[edges[:, 1]], axis=1)
    return edges, length, sharp


def _adjacency(n, edges, cost):
    adj = [[] for _ in range(n)]
    for (u, v), w in zip(edges.tolist(), cost.tolist()):
        adj[u].append((v, w))
        adj[v].append((u, w))
    return adj


def spread(adj, sources, toll=None):
    """Cheapest cost from any source to every point (Dijkstra). toll: extra cost for stepping onto each point."""
    n = len(adj)
    dist = np.full(n, np.inf)
    heap = []
    for s in sources:
        if dist[s] > 0:
            dist[s] = 0.0
            heap.append((0.0, int(s)))
    heapq.heapify(heap)
    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        for v, w in adj[u]:
            nd = d + w + (toll[v] if toll is not None else 0.0)
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return dist


def find_pieces(co, faces, seeds, kind="hinge", size=None, toll=CREASE_TOLL, far_share=FAR_SHARE, info=False, rolls=False, search=False, say=None):
    """The part the seeds sit on, as a bool mask over the given vertices, and a list of pieces (bool masks), one per
    separate region. co: (V, 3); faces: (F, 3); seeds: points in the same frame (nearest surface point each). A spin
    part takes each seed as its own turning piece (spin_piece); hinge and slide parts take all seeds together.
    rolls: the part is what a vehicle rolls on: each wheel is found as a cylinder (wheelfit), from a point placed on it, or by
    search when none is (then it must stand on the ground). search: with points placed,
    also search for the wheels that have none. say: a dict that receives {"not_cut": [{"point", "why"}] for each placed
    point that gave no wheel, "missing": the places a found wheel points to where none was found}.
    info: also return, per piece, {axis, centre, radius} for a turning piece (None for the others)."""
    co = np.asarray(co, dtype=float).reshape(-1, 3)
    inv, wco = weld(co)
    wf = inv[np.asarray(faces, dtype=int).reshape(-1, 3)]
    edges, length, _ = surface_graph(wco, wf)
    if size is None:
        size = float(np.ptp(wco, axis=0).max())
    if rolls and kind == "spin":
        return _rolling_pieces(wco, wf, inv, seeds, size, search or not len(seeds), info, say)
    adj = _adjacency(len(wco), edges, length)
    auto = len(seeds) == 0  # no points placed: the part is found from the shape alone
    if auto:
        seeds = wheel_seeds(wco, wf, size) if kind == "spin" else lid_seeds(wco, size) if kind == "hinge" else []
    src = sorted({_surface_seed(wco, p) for p in seeds})
    found = []
    if not src:  # nothing to start from (a part of a kind that is only found from placed points)
        return (np.zeros(len(co), dtype=bool), [], []) if info else (np.zeros(len(co), dtype=bool), [])
    if kind == "spin":
        for s in src:
            if any(f[0][s] for f in found):
                continue
            piece, a, c, R = spin_piece(wco, wf, edges, s, size, toll, far_share)
            found.append((piece, None if a is None else {"axis": a, "centre": c, "radius": R}))
    else:
        found = [(p, None) for p in _split(_fronts(adj, wco, wf, edges, src, size, toll, far_share), edges, src)]
        if kind == "hinge":
            found = [(seam_cut(wco, edges, p, src, size), None) for p, _ in found]
    found = [f for f in found if f[0].sum() >= MIN_PIECE]
    if auto:  # a found part must look like one: a wheel is round on a level axle and not the whole body; a lid is a piece of it
        keep = []
        for p, i in found:
            share = p.sum() / len(wco)
            if kind == "spin":
                if i is None or abs(i["axis"][2]) > LEVEL_SIN or share > WHEEL_SHARE or i["radius"] < WHEEL_MIN * size:
                    continue
                if any(np.linalg.norm(i["centre"] - j["centre"]) < 0.5 * i["radius"] for _, j in keep):
                    continue  # the same wheel, found from another point of its tread
            if kind == "hinge" and not LID_MIN <= share <= LID_MAX:
                continue
            keep.append((p, i))
        found = keep
    wmask = np.zeros(len(wco), dtype=bool)
    for p, _ in found:
        wmask |= p
    pieces = [p[inv] for p, _ in found]
    if info:
        return wmask[inv], pieces, [i for _, i in found]
    return wmask[inv], pieces


def _rolling_pieces(wco, wf, inv, seeds, size, search, info, say):
    """find_pieces for the wheels a vehicle rolls on (wheelfit)."""
    s = wheelfit.Surface(wco, wf, size)
    found, missing = wheelfit.find(s) if search else ([], [])
    wheels, not_cut = [], []
    for p in seeds:
        if any(wheelfit.holds(w, p) for w in wheels):
            continue  # a second point on a wheel that has one
        hit = [w for w in found if wheelfit.holds(w, p)]
        if hit:
            wheels.append(hit[0])
            continue
        w, why = wheelfit.at(s, p)
        if w is None:
            not_cut.append({"point": blender_to_gltf(p), "why": why})
        elif not any(wheelfit.same(w, o) for o in wheels):
            wheels.append(w)
    if search:
        new = [w for w in wheels if not any(w is f for f in found)]
        wheels, missing = wheelfit.find(s, wheels) if new else (found, missing)  # a clicked wheel points to its partners
        not_cut = [x for x in not_cut if not any(wheelfit.holds(w, gltf_to_blender(x["point"])) for w in wheels)]
    if say is not None:
        say.update(not_cut=not_cut, missing=[blender_to_gltf(m) for m in missing])
    taken = np.zeros(len(wco), dtype=bool)
    masks, infos = [], []
    for w in wheels:
        m = wheelfit.inside(s, w) & ~taken
        if m.sum() < MIN_WHEEL:
            continue
        taken |= m
        masks.append(m[inv])
        infos.append({"axis": w["axis"], "centre": w["centre"], "radius": w["outer"], "wheel": w, "region": wheelfit.region(s, w)})
    return (taken[inv], masks, infos) if info else (taken[inv], masks)


def seam_cut(wco, edges, piece, seeds, size, up=2):
    """A lid sits on its body along a level seam. The weld ring the fronts cut is ragged where the lid's own end panels
    or a clasp lie inside a groove, so a ring with SEAM_SHARE of its points at one height (bins of SEAM_BIN of the
    size) is replaced by the plane through that height: the piece keeps what it had and takes every point above the
    height plus SEAM_TOL of the size that joins it (the lid's end panels and clasp). A ring with no such height leaves the piece as it was. -> the piece."""
    cross = piece[edges[:, 0]] != piece[edges[:, 1]]
    ring = np.unique(edges[cross].ravel())
    ring = ring[piece[ring]]
    if len(ring) < MIN_PIECE:
        return piece
    z = wco[ring, up]
    bins = np.floor(z / (SEAM_BIN * size)).astype(int)
    vals, counts = np.unique(bins, return_counts=True)
    count_of = dict(zip(vals.tolist(), counts.tolist()))
    two = counts + np.array([count_of.get(v + 1, 0) for v in vals.tolist()])  # a bin and the one above it
    k = int(np.argmax(two))
    if two[k] < SEAM_SHARE * len(ring):
        return piece
    sel = (bins == vals[k]) | (bins == vals[k] + 1)
    h = float(z[sel].mean())
    if wco[piece, up].mean() <= h:
        return piece  # a piece that lies below its seam is not a lid
    above = (wco[:, up] > h + SEAM_TOL * size) | piece
    out = _split(above, edges, [int(s) for s in seeds if above[int(s)]])
    return out[0] if out else piece


def _surface_seed(wco, p):
    return int(np.argmin(np.linalg.norm(wco - np.asarray(p, dtype=float), axis=1)))


def lid_seeds(wco, size, up=2):
    """The point of a lid with none placed: the middle of the object's highest points, on the surface."""
    z = wco[:, up]
    top = wco[z >= np.quantile(z, 1.0 - TOP_SHARE)]
    return [wco[_surface_seed(wco, top.mean(axis=0))]]


def wheel_seeds(wco, wfaces, size, up=2):
    """Points on each wheel of an object with none placed. A wheel's tread is a ring of points whose normals point
    through one centre, square to the axle. For each of the object's own axes as the axle, the tread-like points
    (normals square to it) vote along their normals, in the plane square to the axle, for that centre; the biggest
    vote that is a round ring (CIRCLE_COVER of the turn holds points at one radius) is a wheel axle line; its points
    are cut into wheels where they are apart along the axle, and each wheel gives one seed. -> [point] (up to 8)."""
    n = point_normals(wco, wfaces)
    out = []
    cell = HOUGH_CELL * size
    steps = np.arange(-WHEEL_MAX * size, WHEEL_MAX * size + cell, cell)
    for ax in range(3):
        if ax == up:
            continue  # a wheel's axle is level: a turntable is not a wheel
        a = np.zeros(3)
        a[ax] = 1.0
        keep = np.abs(n[:, ax]) < HOUGH_FLAT
        planar = [i for i in range(3) if i != ax]
        P, N = wco[keep][:, planar], n[keep][:, planar]
        ln = np.linalg.norm(N, axis=1)
        ok = ln > 1e-6
        P, N, idx = P[ok], N[ok] / ln[ok][:, None], np.where(keep)[0][ok]
        if len(P) < 25:
            continue
        lo = P.min(axis=0) - WHEEL_MAX * size
        shape = np.ceil((P.max(axis=0) + WHEEL_MAX * size - lo) / cell).astype(int) + 1
        live = np.ones(len(P), dtype=bool)
        for _ in range(4):
            grid = np.zeros(shape, dtype=np.int32)
            pts = P[live, None, :] + N[live, None, :] * steps[None, :, None]
            cells = np.floor((pts - lo) / cell).astype(int)
            good = (cells >= 0).all(axis=2) & (cells < shape).all(axis=2)
            np.add.at(grid, (cells[..., 0][good], cells[..., 1][good]), 1)
            # smooth over the neighbouring cells so a centre between two cells still counts
            g = grid.astype(float)
            sm = sum(np.roll(np.roll(g, i, 0), j, 1) for i in (-1, 0, 1) for j in (-1, 0, 1))
            peak = np.unravel_index(int(np.argmax(sm)), sm.shape)
            if sm[peak] < max(25, HOUGH_SHARE * len(wco)):
                break
            c = lo + (np.array(peak) + 0.5) * cell
            rel = P - c
            d = np.linalg.norm(rel, axis=1)
            through = np.abs(rel[:, 0] * N[:, 1] - rel[:, 1] * N[:, 0]) <= 2 * cell  # the normal's line passes through the centre
            hist, edges_ = np.histogram(d[through], bins=np.arange(WHEEL_MIN * size, WHEEL_MAX * size + cell, cell))
            if hist.max() < 25:
                break
            r = float(edges_[int(np.argmax(hist))] + cell / 2)
            ring = np.abs(d - r) <= CIRCLE_BAND * r
            on = through & (d >= CIRCLE_INNER * r) & (d <= (1 + CIRCLE_OUTER) * r)  # the tread and a rounded tyre's flanks
            live &= ~(ring | through)  # this circle's points do not vote again
            ang = np.arctan2((P - c)[:, 1], (P - c)[:, 0])
            cover = len(set(((ang[on] + np.pi) / (2 * np.pi) * CIRCLE_BINS).astype(int).tolist())) / CIRCLE_BINS
            if cover < CIRCLE_COVER or on.sum() < 25:
                continue
            # one seed per wheel: the circle's points along the axle, split where there is a gap of a tenth of the radius
            t = wco[idx[on], ax]
            order = np.argsort(t)
            cuts = np.where(np.diff(t[order]) > 0.1 * r)[0] + 1
            for grp in np.split(order, cuts):
                if len(grp) >= 8:
                    out.append(wco[idx[on][grp[len(grp) // 2]]])
    return out[:8]


# --- Pivots (numpy; Blender frame: Z up, the object's front facing -Y) -------------------------------------------------

# The way each hinge side lies from the piece, in Blender's frame. Left and right are a person's facing the front.
SIDE_DIRS = {"back": (0.0, 1.0, 0.0), "front": (0.0, -1.0, 0.0), "left": (-1.0, 0.0, 0.0), "right": (1.0, 0.0, 0.0),
             "top": (0.0, 0.0, 1.0), "bottom": (0.0, 0.0, -1.0)}
DOOR_SIDE, LID_SIDE = "left", "back"  # the hinge side "auto" takes when the weld does not show it
STRIP = 3.0  # a weld ring this many times longer than it is wide is a hinge strip: the hinge lies along it
EDGE_SHARE = 0.12  # the hinge edge: the piece's points within this share of its extent of the chosen side
SQUARE_SIN = 0.26  # a hinge or slide line within about 15 degrees of the object's own axes is taken as on that axis


def gltf_to_blender(p):
    x, y, z = p
    return np.array([x, -z, y], dtype=float)


def blender_to_gltf(p):
    x, y, z = p
    return [float(x), float(z), float(-y)]


def principal(pts):
    """-> (centroid, directions by spread largest first (rows), spreads)."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 3)
    c = pts.mean(axis=0)
    evals, evecs = np.linalg.eigh(np.cov((pts - c).T) if len(pts) > 1 else np.eye(3))
    order = np.argsort(evals)[::-1]
    return c, evecs[:, order].T, np.sqrt(np.maximum(evals[order], 0.0))


def outward(face_normals, face_areas):
    """The piece's facing: its faces' area-weighted mean normal (the front of a drawer, the top of a lid)."""
    n = (np.asarray(face_normals) * np.asarray(face_areas)[:, None]).sum(axis=0)
    return n / max(np.linalg.norm(n), 1e-12)


def hinge_line(ring, piece_pts, facing, side="auto", name=""):
    """Where a hinged piece turns. -> (pivot, axis, how). ring: the points where it was welded to the body; piece_pts:
    its own points; facing: its outward normal (outward()).
    auto: a weld ring that is a strip (STRIP times longer than wide) is the hinge itself (a lid modelled open, welded
    only at its hinge); otherwise the hinge goes on the door side (DOOR_SIDE for a door or a gate, LID_SIDE for
    anything else). A chosen side: the hinge is the piece's edge on that side (EDGE_SHARE of its extent), on its
    body-facing face (against facing), and runs along that edge."""
    ring = np.asarray(ring, dtype=float).reshape(-1, 3)
    pts = np.asarray(piece_pts, dtype=float).reshape(-1, 3)
    facing = np.asarray(facing, dtype=float)
    if side == "auto":
        if len(ring) >= 3:
            c, dirs, spread = principal(ring)
            if spread[1] < 1e-9 or spread[0] / spread[1] >= STRIP:
                return c, square(dirs[0]), "weld strip"
        words = "".join(ch.lower() if ch.isalnum() else " " for ch in name).split()
        side = DOOR_SIDE if any(w in ("door", "doors", "gate") for w in words) else LID_SIDE
    d = np.asarray(SIDE_DIRS[side])
    proj = pts @ d
    edge = pts[proj >= proj.max() - EDGE_SHARE * max(np.ptp(proj), 1e-9)]
    depth = edge @ -facing
    back = edge[depth >= depth.max() - EDGE_SHARE * max(np.ptp(pts @ facing), 1e-9)]
    if len(back) < 2:
        back = edge
    c, dirs, spread = principal(back)
    axis = dirs[0]
    if spread[0] < 1e-9:
        axis = np.cross(d, facing)
        axis /= max(np.linalg.norm(axis), 1e-12)
    # the axis lies across the chosen side: keep only its part square to d
    axis = axis - d * (axis @ d)
    axis /= max(np.linalg.norm(axis), 1e-12)
    return c, square(axis), f"{side} edge"


def square(axis):
    """axis snapped onto the nearest of the object's own axes when it is within SQUARE_SIN of it (models are made
    upright and facing front, so a hinge or a drawer runs along one of them; a few degrees off is the mesh's noise)."""
    a = np.asarray(axis, dtype=float)
    a = a / max(np.linalg.norm(a), 1e-12)
    i = int(np.argmax(np.abs(a)))
    if np.sqrt(max(1.0 - a[i] ** 2, 0.0)) <= SQUARE_SIN:
        out = np.zeros(3)
        out[i] = np.sign(a[i])
        return out
    return a


def roll_axis(axis):
    """A wheel's axis pointed so that turning it the positive way (right hand) rolls the object toward its front
    (-Y): every wheel of a cart then spins the same way. On the ground a wheel rolling toward the front turns about
    up x front = +X; an axis that is not across the object keeps the side of its largest part positive."""
    a = np.asarray(axis, dtype=float)
    a = a / max(np.linalg.norm(a), 1e-12)
    i = int(np.argmax(np.abs(a)))
    return a if a[i] >= 0 else -a


def turn(pts, pivot, axis, deg):
    """pts turned by deg degrees about the line through pivot along axis (right hand)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    t = np.radians(deg)
    p = np.asarray(pts, dtype=float) - pivot
    return pivot + p * np.cos(t) + np.cross(a, p) * np.sin(t) + np.outer(p @ a, a) * (1 - np.cos(t))


def point_normals(wco, wfaces):
    f = np.asarray(wfaces, dtype=int)
    fn = np.cross(wco[f[:, 1]] - wco[f[:, 0]], wco[f[:, 2]] - wco[f[:, 0]])  # area weighted
    vn = np.zeros_like(wco)
    for k in range(3):
        np.add.at(vn, f[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1), 1e-12)[:, None]


def revolution_axis(p, n, rounds=8):
    """The axis of a surface of revolution through points p with normals n: every normal of such a surface meets the
    axis, which is linear in the axis' Plucker coordinates (a, m): (p x n) . a + n . m = 0 (Pottmann and Wallner).
    Reweighted least squares drops points that do not fit (the body round a wheel). -> (direction, a point on it,
    inlier weights)."""
    v = np.hstack([np.cross(p, n), n])
    w = np.ones(len(p))
    for _ in range(rounds):
        M = (v * w[:, None]).T @ v
        evals, evecs = np.linalg.eigh(M)
        x = evecs[:, 0]
        a, m = x[:3], x[3:]
        na = np.linalg.norm(a)
        if na < 1e-9:
            break
        a, m = a / na, m / na
        r = np.abs(v @ np.r_[a, m])  # the distance of each normal line from the axis, roughly, in metres
        s = max(np.median(r) * 3.0, 1e-4)
        w = 1.0 / (1.0 + (r / s) ** 2)
    c = np.cross(a, m)  # the axis point nearest the origin
    return a, c, w


def axis_through(p, n, a, rounds=8):
    """Where an axis of known direction a lies so that the normals meet it: c . (n x a) = n . (a x p) for each point,
    linear in c (solved across a, reweighted like revolution_axis). -> (a point on the axis, inlier weights)."""
    A = np.cross(n, a)
    b = np.einsum("ij,ij->i", n, np.cross(np.broadcast_to(a, p.shape), p))
    w = np.ones(len(p))
    c = p.mean(axis=0)
    for _ in range(rounds):
        sw = np.sqrt(w)[:, None]
        c = np.linalg.lstsq(A * sw, b * sw[:, 0], rcond=None)[0]
        res = np.abs(A @ c - b)
        sc = max(np.median(res) * 3.0, 1e-4)
        w = 1.0 / (1.0 + (res / sc) ** 2)
    c = c - a * (c @ a)
    return c, w


def axis_guesses(p, n):
    """Axis candidates for a patch of a turning part: the full solve (revolution_axis), and, for a patch that is
    mostly tread (where the full solve has no single answer), the direction the normals vary least in, placed by
    axis_through. -> [(direction, point)]."""
    a1, c1, _ = revolution_axis(p, n)
    out = [(a1, c1)]
    evals, evecs = np.linalg.eigh(n.T @ n)
    a2 = evecs[:, 0]
    c2, _ = axis_through(p, n, a2)
    out.append((a2, c2))
    return out


def spin_piece(wco, wfaces, edges, start, size, toll=CREASE_TOLL, far_share=FAR_SHARE, up=2):
    """A turning part (a wheel) from one seed point. -> (welded mask, axis, centre, radius).
    1. First guesses round the seed: the surface fronts from it, and the plain surface near it, each cut to BALLS
       shares of the asset's size.
    2. Each guess gives axes from its normals (axis_guesses) and each axis a cylinder (_cylinder).
    3. The cylinder kept is the one whose piece best fits a turning shape: points whose normals meet the axis count
       for it, the others MISFIT times against it."""
    adj = _adjacency(len(wco), edges, np.linalg.norm(wco[edges[:, 0]] - wco[edges[:, 1]], axis=1))
    first = _fronts(adj, wco, wfaces, edges, [start], size, toll, far_share)
    plain = spread(adj, [start])
    n = point_normals(wco, wfaces)
    best, best_score = (first, None, None, None), -np.inf
    tried = []
    for ball in BALLS:
        for guess in (first & (plain <= ball * size), plain <= ball * size):
            idx = np.where(guess)[0]
            if len(idx) < MIN_PIECE or any(np.array_equal(idx, t) for t in tried):
                continue
            tried.append(idx)
            for a, c in axis_guesses(wco[idx], n[idx]):
                got = _cylinder(wco, n, edges, start, a, c, up)
                if got is None:
                    continue
                piece, meets, centre, R = got
                score = float(meets[piece].sum()) - MISFIT * float((~meets[piece]).sum())
                if score > best_score:
                    best, best_score = (piece, a, centre, R), score
    if best[1] is not None:
        best = (round_trim(wco, edges, best[0], best[1], best[2], best[3], start),) + tuple(best[1:])
    return best


def round_trim(wco, edges, piece, a, c, R, start):
    """A wheel looks the same all the way round its axis; what the cylinder also caught (a bit of the tray the tyre
    touches, the fork's ends at the hub) does not. Each piece point's profile cell (distance from the axis, place along
    it; ROUND_CELL of the radius, with its eight neighbours) counts the slices of the turn (ROUND_BINS) that have
    points in it; points whose cell has fewer than ROUND_SHARE of them are not round. Not-round patches that touch the
    piece's edge go back to the body; not-round patches inside the wheel (spokes) stay. -> the trimmed piece."""
    idx = np.where(piece)[0]
    rel = wco[idx] - c
    t = rel @ a
    radial = rel - np.outer(t, a)
    r = np.linalg.norm(radial, axis=1)
    e1 = np.cross(a, (1.0, 0.0, 0.0) if abs(a[0]) < 0.9 else (0.0, 1.0, 0.0))
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    ang = np.arctan2(radial @ e2, radial @ e1)
    sl = ((ang + np.pi) / (2 * np.pi) * ROUND_BINS).astype(int) % ROUND_BINS
    step = ROUND_CELL * R
    ci, cj = np.floor(r / step).astype(int), np.floor(t / step).astype(int)
    seen = {}
    for i, j, k in zip(ci.tolist(), cj.tolist(), sl.tolist()):
        seen.setdefault((i, j), set()).add(k)
    cover = np.empty(len(idx))
    for n_, (i, j) in enumerate(zip(ci.tolist(), cj.tolist())):
        got = set()
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                got |= seen.get((i + di, j + dj), set())
        cover[n_] = len(got) / ROUND_BINS
    flat = np.zeros(len(wco), dtype=bool)
    flat[idx[cover < ROUND_SHARE]] = True
    flat[start] = False
    edge = np.zeros(len(wco), dtype=bool)  # piece points with a neighbour outside the piece
    cross = piece[edges[:, 0]] != piece[edges[:, 1]]
    edge[edges[cross].ravel()] = True
    edge &= piece
    drop = _split(flat, edges, np.where(flat & edge)[0].tolist())
    out = piece.copy()
    for d in drop:
        out &= ~d
    return _split(out, edges, [start])[0]


def _cylinder(wco, n, edges, start, a, c, up):
    """The piece inside the cylinder round axis (a, c) that holds the seed. -> (piece, meets, centre, radius) or None.
    The radius: a wheel with a level axis that stands on the ground (a tread, points facing out from the axis
    (TREAD_DOT) whose normals meet it, within BAND of the axis height above the asset's lowest point) takes the axis
    height; else the outermost tread joined to the seed over surface whose normals meet the axis. The width: the tread's axial range
    (within BAND of the radius), connected to the seed inside the radius and at most WIDTH times the radius from it,
    plus SIDE times the radius each side for the side walls."""
    rel = wco - c
    t = rel @ a
    radial = rel - np.outer(t, a)
    r = np.linalg.norm(radial, axis=1)
    u = radial / np.maximum(r, 1e-12)[:, None]
    meets = np.abs(np.einsum("ij,ij->i", n, np.cross(np.broadcast_to(a, u.shape), u))) < MERIDIAN_SIN
    outward = np.einsum("ij,ij->i", n, u) > TREAD_DOT
    ts = t[start]
    R = None
    if abs(a[up]) < LEVEL_SIN:  # a level axis: a wheel standing on the ground has a tread at the axis height
        h = float((c + a * ts)[up] - wco[:, up].min())
        if h > 0 and (meets & outward & (np.abs(r - h) <= BAND * h) & (np.abs(t - ts) <= WIDTH * h)).sum() >= 3:
            R = h
    if R is None:  # else the outermost tread joined to the seed over surface whose normals meet the axis
        seen = _split(meets | (np.arange(len(r)) == start), edges, [start])[0]
        tread = seen & outward & (np.abs(t - ts) <= WIDTH * max(r[seen].max(), 1e-6))
        if tread.sum() < 3:
            return None
        R = float(np.quantile(r[tread], 0.95))
    near_t = np.abs(t - ts) <= WIDTH * R
    reach = _split((r <= R * (1 + RIM)) & near_t | (np.arange(len(r)) == start), edges, [start])[0]
    band = reach & meets & outward & (np.abs(r - R) <= BAND * R)
    lo, hi = np.quantile(t[band], [0.01, 0.99]) if band.sum() >= 3 else (ts, ts)
    lo, hi = min(lo, ts) - SIDE * R, max(hi, ts) + SIDE * R
    inside = (r <= R * (1 + RIM)) & (t >= lo) & (t <= hi)
    inside[start] = True
    piece = _split(inside, edges, [start])[0]
    centre = c + a * (lo + hi) / 2.0
    return piece, meets, centre, R


def _fronts(adj, wco, wfaces, edges, src, size, toll, far_share):
    sharp = surface_graph(wco, wfaces)[2]
    plain = spread(adj, src)
    reach = np.isfinite(plain)
    cut = np.quantile(plain[reach], 1.0 - far_share)
    far = np.where(reach & (plain >= cut))[0]
    tolls = toll * size * sharp ** 2
    return reach & (spread(adj, src, tolls) < spread(adj, far, tolls))


def _split(mask, edges, seeds):
    """The connected parts of mask (over the welded edges) that hold a seed."""
    n = len(mask)
    parent = np.arange(n)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    keep = mask[edges[:, 0]] & mask[edges[:, 1]]
    for u, v in edges[keep].tolist():
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
    roots = {}
    for s in seeds:
        if mask[s]:
            roots.setdefault(find(s), None)
    out = []
    lab = np.array([find(i) for i in range(n)])
    for r in roots:
        out.append(mask & (lab == r))
    return out


FPS = 30  # clips: one second to open or close, one turn a second
INSIDE_LIMIT = 0.02  # pass mark 5: at most this share of a piece's points inside the body when it is open
CLOSE_STEP = 2.0  # degrees per step when a part modelled open is turned shut
HINGE_CLEAR = 0.15  # the inside test counts only a hinged piece's points farther from the hinge than this share of its reach



def hollow_plan(me, co, tri, pieces, size, nudge=0.0):  # pragma: no cover
    """Whether one of the found pieces is a lid that can be made hollow (blender/hollow.py), and the cut for it.
    -> (plan, None) or (None, why); (None, None) when no piece is a lid to try."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    lids = [i for i, pc in enumerate(pieces) if pc["part"]["kind"] == "hinge" and hollow.lid_names(pc["part"]["name"])
            and not pc["part"].get("open_at_rest") and pc["part"].get("side", "auto") not in ("top", "bottom")]
    if not lids:
        return None, None
    if len({pieces[i]["part"]["name"] for i in lids}) > 1:
        return None, "more than one lid is named"
    if me.uv_layers.active is None:
        return None, "the model has no texture coordinates"
    inv, wco = weld(co)
    wf = inv[tri]
    found = np.zeros(len(wco), dtype=bool)
    for i in lids:
        found[inv[pieces[i]["mask"]]] = True
    seam = hollow.seam_height(wco, wf, hollow.ring_height(wco, wf, found, size))
    if seam is None:
        return None, "no level seam was found"
    z, how = seam
    z += nudge * size
    low, high = wco.min(axis=0), wco.max(axis=0)
    share = (high[2] - z) / max(high[2] - low[2], 1e-9)
    if not hollow.LID_SHARE[0] <= share <= hollow.LID_SHARE[1]:
        return None, "the seam is not where a lid's would be"
    points = [gltf_to_blender(p) for p in pieces[lids[0]]["part"].get("locations") or []]
    if any(p[2] < z - hollow.POINT_TOL * size for p in points):
        return None, "a point placed on the lid lies under the seam"
    loops = hollow.preview(me, z)
    if hollow.already_hollow(loops):
        return None, "the model already has an inside there"
    if not hollow.section_fits(loops, low[:2], high[:2]):
        return None, "the cut at the seam is not as wide as the object"
    uvl = me.uv_layers.active.data
    uv_tris = np.array([[uvl[li].uv[:] for li in p.loop_indices] for p in me.polygons], dtype=float)
    squares = hollow.texture_squares(uv_tris)
    if squares is None:
        return None, "the texture has no free room for the inside"
    area = sum(p.area for p in me.polygons)
    closed = BVHTree.FromPolygons([Vector(v) for v in co.tolist()], tri.tolist())
    return {"lids": lids, "z": float(z), "how": how, "inner": squares[0], "rim": squares[1], "closed": closed,
            "tile": hollow.tile_size(uv_tris, area, squares[0][2], size), "wall": hollow.WALL * size}, None


def lid_hinge(ring, side, size):
    """The hinge of a lid cut level: along the chosen edge (the back by default) of the cut section, at the seam. The
    edge is read slice by slice across the section and taken near the inner end of what the slices reach, so a hinge
    strap or a latch that sticks out does not carry the axis away from the box and leave a slit; the little that sticks
    out then turns into the body, out of sight. ring: the section's points (n, 3). -> (pivot, axis, how)."""
    side = "back" if side in (None, "auto") else side
    d = np.asarray(SIDE_DIRS[side])
    ring = np.asarray(ring, dtype=float)
    axis = np.cross(d, (0.0, 0.0, 1.0))
    axis /= np.linalg.norm(axis)
    along, out = ring @ axis, ring @ d
    mid = (along.max() + along.min()) / 2.0
    cuts = np.linspace(mid - 0.45 * np.ptp(along), mid + 0.45 * np.ptp(along), 25)
    reach = []
    closed = np.vstack([ring, ring[:1]])
    a, b = closed[:-1] @ axis, closed[1:] @ axis
    oa, ob = closed[:-1] @ d, closed[1:] @ d
    for c in cuts:
        hit = ((a <= c) & (b > c)) | ((b <= c) & (a > c))
        if hit.any():
            t = (c - a[hit]) / (b[hit] - a[hit])
            reach.append(float((oa[hit] + t * (ob[hit] - oa[hit])).max()))
    at = float(np.quantile(reach, 0.3)) if reach else float(out.max())
    pivot = axis * mid + d * at
    pivot[2] = ring[:, 2].mean()
    return pivot, axis, f"{side} edge"


def main(hollow_on=True, hollow_skipped=None, attempt=0):  # pragma: no cover - runs inside Blender
    """blender -b --python moving_parts.py -- <in.glb> <out_rig.glb> <out_anim.glb> --parts <json> --report <json>
    [--hollow] [--budget <triangles the look and platform aim at>]

    --hollow: a lid on a level seam is cut flat there and both halves are made hollow (blender/hollow.py); the report's
    `hollow` is the plan the inside is painted from, or `hollow_skipped` says why the lid was cut the plain way.

    --parts: {"parts": [{name, kind, locations (glTF frame), side, open_at_rest, angle | distance}]} (declared_parts.for_moving,
    written by declared_parts.write_placed; a bare list is read too).
    Writes out_rig.glb (the body, and each piece under its own pivot node, no animation) and out_anim.glb (the same
    with the clips) and the report. Every node is named for the engines: the pivot '<part>_<n>_Pivot' (still, its Z
    along the axis), its child '<part>_<n>' that the clips turn about Z or move along Z, and the piece's mesh
    '<part>_<n>_Mesh' under it. The body mesh keeps its name. Clips: hinge and slide '<part>_open' and '<part>_close'
    (FPS frames, eased), spin '<part>_spin' (one turn, linear, loops)."""
    import bmesh
    import bpy
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _common  # noqa: E402

    argv = _common.after_double_dash()
    src, out_rig, out_anim = (os.path.abspath(x) for x in argv[:3])
    report_path = _common.opt("--report", None)
    with open(_common.opt("--parts", ""), encoding="utf-8") as fh:
        parts = json.load(fh)
    if isinstance(parts, dict):  # declared_parts.write_placed's {"parts": [...]}
        parts = parts.get("parts") or []
    report = {"ok": False, "fps": FPS, "parts": [], "clips": []}
    if hollow_skipped:
        report["hollow_skipped"] = hollow_skipped
    _common.open_glb(src)
    scene = bpy.context.scene
    scene.render.fps, scene.render.fps_base = FPS, 1.0  # a clip of FPS frames is one second in the files (the empty scene runs at 24)
    meshes = [o for o in scene.objects if o.type == "MESH"]
    if not meshes:
        report["reason"] = "no mesh"
        return _write(report, report_path)
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    body = meshes[0]
    bpy.context.view_layer.objects.active = body
    if len(meshes) > 1:
        bpy.ops.object.join()
    mw = body.matrix_world.copy()
    body.parent = None
    body.matrix_world = mw
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    for o in [o for o in scene.objects if o is not body]:
        bpy.data.objects.remove(o, do_unlink=True)
    # Weld the seam copies (corner data such as UVs and normals stays on the corners).
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=WELD)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(body.data)
    bm.free()
    report["source"] = _edges(body)  # the model as it came: the pass adds no open or folded edges to these
    me = body.data
    co = np.array([v.co[:] for v in me.vertices], dtype=float)
    tri = np.array([p.vertices[:] for p in me.polygons], dtype=int)
    size = float(np.ptp(co, axis=0).max())
    owner = np.full(len(co), -1, dtype=int)  # which piece (index into pieces) claims each vertex
    pieces = []  # {part, n, mask, info}
    for part in parts:
        seeds = [gltf_to_blender(p) for p in part.get("locations") or []]  # none placed: find_pieces looks for it by shape
        said = {}
        _, masks, infos = find_pieces(co, tri, seeds, kind=part["kind"], size=size, info=True, rolls=bool(part.get("rolls")),
                                      search=bool(part.get("search")), say=said)
        for k, v in said.items():
            report.setdefault(k, []).extend({**x, "name": part["name"]} if isinstance(x, dict) else x for x in v)
        for n, (m, inf) in enumerate(zip(masks, infos), start=1):
            m = m & (owner < 0)
            if m.sum() < (MIN_WHEEL if part.get("rolls") else MIN_PIECE):
                continue
            owner[m] = len(pieces)
            pieces.append({"part": part, "n": n, "mask": m, "info": inf})
    report["size_m"] = round(size, 4)
    # the Hover settings as JSON (hover_settings); every slider at 0, or none given, is no hover.
    hover = hover_settings(json.loads(_common.opt("--hover", "{}") or "{}"))
    hover_any = any(hover[m] > 0 for m in HOVER_MOTIONS)
    if not pieces and not hover_any:  # a hover moves the whole object, with or without a part
        report["reason"] = "no piece found at the points"
        return _write(report, report_path)
    rest_co = co.copy()
    rollers = [pc["info"] for pc in pieces if "region" in (pc["info"] or {})]
    for inf in rollers:  # read before the cut, which changes the mesh
        inf["wheel"]["profile"] = wheelfit.profile(wheelfit.Surface(co, tri, size), inf["wheel"])
    if rollers:  # the mesh is cut along each wheel's flat ends, so its face is flat and no piece of the axle goes with it
        for inf in rollers:
            _slice(body, inf["wheel"], inf["region"])
        me = body.data
        tri = np.array([p.vertices[:] for p in me.polygons], dtype=int)
        co = np.array([v.co[:] for v in me.vertices], dtype=float)
        owner = np.r_[owner, np.full(len(co) - len(owner), -1, dtype=int)]
        cut = wheelfit.Surface(co, tri, size)
    inside = None
    lean = 0 < int(_common.opt("--budget", "0") or 0) <= hollow.LEAN_BUDGET
    if hollow_on and "--hollow" in argv and not rollers:
        inside, why = hollow_plan(me, co, tri, pieces, size, hollow.NUDGES[attempt])
        if why:
            report["hollow_skipped"] = why
        if inside:
            hollow.cut_level(me, inside["z"])
            tri = np.array([p.vertices[:] for p in me.polygons], dtype=int)
            co = np.array([v.co[:] for v in me.vertices], dtype=float)
            owner = np.r_[owner, np.full(len(co) - len(owner), -1, dtype=int)]
    # Faces: a face goes to the piece holding two or three of its corners. Mark them, then separate piece by piece.
    tag = me.attributes.get("vgac_piece") or me.attributes.new("vgac_piece", "INT", "FACE")
    fo = np.full(len(tri), -1, dtype=int)
    for i, pc in enumerate(pieces):
        if "region" in (pc["info"] or {}):  # a rolling wheel: the faces within its own cylinder
            fo[wheelfit.faces(cut, pc["info"]["wheel"], pc["info"]["region"]) & (fo < 0)] = i
        else:
            fo[(owner[tri] == i).sum(axis=1) >= 2] = i
    if inside:  # the lid is everything above the seam
        fo[np.isin(fo, inside["lids"])] = -1
        fo[(co[tri][:, :, 2].mean(axis=1) > inside["z"]) & (fo < 0)] = inside["lids"][0]
    mine = [i for i, pc in enumerate(pieces) if "region" in (pc["info"] or {})]
    if mine:
        for i in list(mine):  # a wheel that cannot be cut without taking something fixed is left on, and named
            w = pieces[i]["info"]["wheel"]
            if not wheelfit.clean(cut, fo == i, w):
                fo[fo == i] = -1
                mine.remove(i)
                hit = [p for p in pieces[i]["part"].get("locations") or [] if wheelfit.holds(w, gltf_to_blender(p))]
                report["not_cut"] = (report.get("not_cut") or []) + [{"point": p, "why": "joined", "name": pieces[i]["part"]["name"]} for p in hit]
                report["missing"] = (report.get("missing") or []) + [blender_to_gltf(w["centre"])]
        if not mine and all("region" in (pc["info"] or {}) for pc in pieces) and not hover_any:
            report["reason"] = "no piece found at the points"
            return _write(report, report_path)
        area = np.linalg.norm(np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]), axis=1)
        loose = wheelfit.scraps(cut, fo < 0, [(pieces[i]["info"]["wheel"], pieces[i]["info"]["region"], area[fo == i].sum()) for i in mine])
        fo[loose >= 0] = np.array(mine)[loose[loose >= 0]]
        for i in mine:  # what the bits bring past the wheel's own shape goes back to the body
            w = pieces[i]["info"]["wheel"]
            keep = wheelfit.trim(cut, fo == i, w)
            fo[(fo == i) & ~keep] = -1
        fo = wheelfit.lone(cut, fo, mine)
    tag.data.foreach_set("value", fo.tolist())
    objs = []
    for i, pc in enumerate(pieces):
        vals = [0] * len(me.polygons)
        me.attributes["vgac_piece"].data.foreach_get("value", vals)
        if i not in vals:
            continue
        sel = [v == i for v in vals]
        me.polygons.foreach_set("select", sel)
        me.vertices.foreach_set("select", [False] * len(me.vertices))
        me.edges.foreach_set("select", [False] * len(me.edges))
        for p in me.polygons:
            if p.select:
                for vi in p.vertices:
                    me.vertices[vi].select = True
        me.update()
        bpy.ops.object.select_all(action="DESELECT")
        body.select_set(True)
        bpy.context.view_layer.objects.active = body
        before = set(scene.objects)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_mode(type="FACE")
        bpy.ops.mesh.separate(type="SELECTED")
        bpy.ops.object.mode_set(mode="OBJECT")
        new = [o for o in scene.objects if o not in before]
        if not new:
            continue
        ob = new[0]
        ob.name = f"{_node(pc['part']['name'])}_{pc['n']}_Mesh"
        ob.data.name = ob.name
        pc["obj"] = ob
        objs.append(ob)
        me = body.data
    if inside:
        lid = pieces[inside["lids"][0]]
        try:
            if "obj" not in lid:
                raise hollow.NotHollow("nothing lies above the seam")
            top = hollow.build(lid["obj"], inside["z"], True, inside["closed"], inside["wall"], size, lean)
            base = hollow.build(body, inside["z"], False, inside["closed"], inside["wall"], size, lean)
            made = [_edges(lid["obj"]), _edges(body)] + [_edges(o) for o in objs if o is not lid["obj"]]
            if any(sum(m[k] for m in made) > report["source"][k] for k in ("folded_edges",)):
                raise hollow.NotHollow("the inside folds into itself")
            samples = hollow.wall_samples(body.data, inside["z"])
            if not samples:
                raise hollow.NotHollow("no outer wall to take the colour from")
            for o in (lid["obj"], body):
                hollow.map_inside(o, inside["tile"], inside["inner"], inside["rim"], lean)
            lid["hinge"] = lid_hinge(top["ring"], lid["part"].get("side", "auto"), size)
            report["hollow"] = {"part": lid["part"]["name"], "lean": lean, "seam_m": round(inside["z"], 4), "seam_how": inside["how"],
                                "wall_m": round(inside["wall"], 4), "depth_m": round(base["depth"], 4),
                                "lid_depth_m": round(top["depth"], 4), "tile_m": round(inside["tile"], 4),
                                "inner_square": [round(x, 6) for x in inside["inner"]],
                                "rim_square": [round(x, 6) for x in inside["rim"]], "samples": samples}
        except hollow.NotHollow as e:
            if str(e) == hollow.RIM_OPEN and attempt + 1 < len(hollow.NUDGES):
                return main(attempt=attempt + 1)
            return main(hollow_on=False, hollow_skipped=str(e))
    # Close every opening the cut left, on the body and on each piece; note each piece's weld ring.
    for pc in pieces:
        if "obj" in pc:
            pc["ring"] = _cap(pc["obj"])
    if objs:  # nothing was cut: leave the model as it came
        _cap(body)
    body_pts = np.array([v.co[:] for v in body.data.vertices], dtype=float)
    centre_body = body_pts.mean(axis=0)
    bvh = BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get())

    def inside_share(pts):
        n_in = 0
        for p in pts:
            hit = bvh.find_nearest(Vector(p))
            if hit[0] is not None and (Vector(p) - hit[0]).dot(hit[1]) < -1e-5:
                n_in += 1
        return n_in / max(len(pts), 1)

    clip_rows = {}
    movers = []
    for pc in pieces:
        if "obj" not in pc:
            continue
        part, ob = pc["part"], pc["obj"]
        kind = part["kind"]
        pm = ob.data
        pts = np.array([v.co[:] for v in pm.vertices], dtype=float)
        sample = pts[np.linspace(0, len(pts) - 1, min(len(pts), 400)).astype(int)]
        capv = [0] * len(pm.polygons)
        if pm.attributes.get("vgac_cap"):
            pm.attributes["vgac_cap"].data.foreach_get("value", capv)
        own = [p for p, c in zip(pm.polygons, capv) if not c] or list(pm.polygons)
        facing = outward(np.array([p.normal[:] for p in own]), np.array([p.area for p in own]))
        node = f"{_node(part['name'])}_{pc['n']}"
        row = {"name": part["name"], "kind": kind, "piece": pc["n"], "node": node,
               "vertices": len(pm.vertices), "faces": len(pm.polygons), "open_at_rest": bool(part.get("open_at_rest"))}
        if kind == "spin":
            inf = pc["info"] or {}
            pivot = np.asarray(inf.get("centre", pts.mean(axis=0)), dtype=float)
            axis = roll_axis(inf.get("axis", (1.0, 0.0, 0.0)))
            row.update(how="axis from the normals", radius=round(float(inf.get("radius", 0.0)), 4))
            _round_caps(ob, axis, pivot)
            if "wheel" in inf:
                _shape_or_fan(ob, inf["wheel"], row)
            amount, sign = 360.0, 1.0
        elif kind == "hinge":
            pivot, axis, how = pc.get("hinge") or hinge_line(pc.get("ring", np.zeros((0, 3))), pts, facing,
                                                             part.get("side", "auto"), part["name"])
            pivot = pivot + axis * float((pts.mean(axis=0) - pivot) @ axis)  # the point of the line level with the piece's middle
            row["how"] = how
            want = float(part.get("angle", 100.0))
            # the inside test leaves out the strip along the hinge, which touches the body at every angle
            off = np.linalg.norm(np.cross(sample - pivot, axis / np.linalg.norm(axis)), axis=1)
            sample = sample[off > HINGE_CLEAR * max(float(off.max()), 1e-9)]
            base = inside_share(sample)
            row["inside_rest"] = round(base, 4)
            if part.get("open_at_rest"):
                # turned shut: the way that brings it nearer the body, as far as it goes without passing into it
                d0 = np.linalg.norm(pts.mean(axis=0) - centre_body)
                sign = 1.0 if np.linalg.norm(turn(pts, pivot, axis, 10).mean(axis=0) - centre_body) < d0 else -1.0
                amount = 0.0
                while amount + CLOSE_STEP <= 180.0 and inside_share(turn(sample, pivot, axis, sign * (amount + CLOSE_STEP))) - base <= INSIDE_LIMIT:
                    amount += CLOSE_STEP
                row["inside_shut"] = round(inside_share(turn(sample, pivot, axis, sign * amount)), 4)
            else:
                tries = []
                for s_ in (1.0, -1.0):
                    moved = turn(sample, pivot, axis, s_ * want)
                    tries.append((round(inside_share(moved), 3), -float(np.linalg.norm(moved.mean(axis=0) - centre_body)), s_))
                tries.sort()
                sign, amount = tries[0][2], want
                if pc.get("hinge"):  # a hollow lid opens upward: into the empty body would also read as clear of it
                    sign = max((1.0, -1.0), key=lambda s_: turn(pts, pivot, axis, s_ * 10.0)[:, 2].mean())
                row["inside_open"] = next(t[0] for t in tries if t[2] == sign)
        else:  # slide
            axis = square(facing)
            pivot = pts.mean(axis=0)
            behind = float((body_pts @ -axis).max() - (pivot @ -axis))
            amount = float(part.get("distance", 0.8)) * max(behind, 0.0)
            sign = -1.0 if part.get("open_at_rest") else 1.0
            row.update(how="the piece's facing", depth_behind=round(behind, 4))
            if not part.get("open_at_rest"):
                _extrude_back(pm, axis, amount)  # the drawer's sides, hidden in the body when shut
                row["inside_open"] = round(inside_share(sample + axis * amount), 4)
        axis = np.asarray(axis, dtype=float) / max(np.linalg.norm(axis), 1e-12)
        row.update(pivot=blender_to_gltf(pivot), axis=blender_to_gltf(axis), sign=sign,
                   amount=round(float(amount), 4), unit="metres" if kind == "slide" else "degrees")
        # Nodes: the still pivot (its Z along the axis), the moving node, the piece's mesh.
        piv = bpy.data.objects.new(node + "_Pivot", None)
        scene.collection.objects.link(piv)
        m4 = Vector(axis.tolist()).to_track_quat("Z", "Y").to_matrix().to_4x4()
        m4.translation = Vector(pivot.tolist())
        piv.matrix_world = m4
        mov = bpy.data.objects.new(node, None)
        scene.collection.objects.link(mov)
        mov.parent = piv
        movers.append(mov)
        mov.rotation_mode = "XYZ"
        bpy.context.view_layer.update()
        ob.parent = mov
        ob.matrix_parent_inverse = mov.matrix_world.inverted()
        clips = _clips(mov, kind, sign, amount, bool(part.get("open_at_rest")), _node(part["name"]))
        for c in clips:
            clip_rows.setdefault(c["name"], c)
        row["clips"] = [c["name"] for c in clips]
        report["parts"].append(row)
    # Hover: the whole object hangs from one root empty, which the clip moves; the pivots and the body are its
    # children at the same place, so the rest pose does not change.
    hover_row = None
    if hover_any and meshes:
        root = bpy.data.objects.new("Hover", None)
        scene.collection.objects.link(root)
        root.rotation_mode = "XYZ"
        for o in [o for o in scene.objects if o is not root and o.parent is None and o.type in ("MESH", "EMPTY")]:
            o.parent = root
            o.matrix_parent_inverse = root.matrix_world.inverted()
        hover_row = _hover_clip(root, hover, size)
        clip_rows.setdefault("hover", hover_row)
        report["hover"] = {"values": hover, **hover_clip_lengths(hover)}
    # The rest pose: no clip playing (the tracks would otherwise show each clip's first frame).
    tracks = [t for o in scene.objects if o.animation_data for t in o.animation_data.nla_tracks]
    for t in tracks:
        t.mute = True
    for o in movers:  # each scene update writes the playing tracks' values back into the nodes: set them still again
        o.location = (0.0, 0.0, 0.0)
        o.rotation_euler = (0.0, 0.0, 0.0)
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    # Closed and whole: every mesh at rest has no open and no folded edges.
    report["meshes"] = {o.name: _edges(o) for o in [body] + objs}
    report["added_open_edges"] = sum(m["open_edges"] for m in report["meshes"].values()) - report["source"]["open_edges"]
    report["added_folded_edges"] = sum(m["folded_edges"] for m in report["meshes"].values()) - report["source"]["folded_edges"]
    if "hollow" in report and report["added_open_edges"] > 0:
        if attempt + 1 < len(hollow.NUDGES):
            return main(attempt=attempt + 1)
        return main(hollow_on=False, hollow_skipped="the cut left an opening")
    # Rest unchanged (pass mark 3): every original point is still on the model at rest; the caps add points.
    world = []
    for o in [body] + objs:
        world += [(o.matrix_world @ v.co)[:] for v in o.data.vertices]
    worst, moved = _nearest(rest_co, np.array(world))
    report["rest_offset_m"] = round(worst, 6)
    report["rest_moved_points"] = len(moved)
    if len(moved):
        report["rest_moved_where"] = [blender_to_gltf(q) for q in moved[:: max(1, len(moved) // 8)][:8]]
    report["clips"] = list(clip_rows.values())
    for o in scene.objects:
        o.select_set(o.type in ("MESH", "EMPTY"))
    bpy.context.view_layer.objects.active = body
    bpy.ops.export_scene.gltf(filepath=out_rig, export_format="GLB", use_selection=True, export_animations=False)
    for t in tracks:
        t.mute = False
    bpy.ops.export_scene.gltf(filepath=out_anim, export_format="GLB", use_selection=True, export_animations=True,
                              export_animation_mode="NLA_TRACKS", export_force_sampling=True)
    report["ok"] = bool(report["parts"]) or hover_row is not None
    return _write(report, report_path)


def _write(report, path):  # pragma: no cover
    if path:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print("MOVING_PARTS_OK" if report.get("ok") else "MOVING_PARTS_SKIPPED", report.get("reason", ""))
    return report


def _node(name):
    """A part's name as a node name: letters, digits and underscores."""
    out = "".join(ch if ch.isalnum() else "_" for ch in str(name).strip())
    return "_".join(w for w in out.split("_") if w) or "part"


def _nearest(pts, ref):  # pragma: no cover
    """Largest distance from any of pts to the nearest of ref."""
    from mathutils.kdtree import KDTree
    kd = KDTree(len(ref))
    for i, p in enumerate(ref):
        kd.insert(p.tolist(), i)
    kd.balance()
    d = np.array([kd.find(p.tolist())[2] for p in pts])
    return float(d.max()), np.asarray(pts)[d > 1e-4]


def _cap(ob):  # pragma: no cover
    """Close every opening of ob's mesh: each boundary loop becomes a fan round its centre (faces marked vgac_cap). The
    whole cap takes one colour: the texture point in the middle of the largest face along its edge (the ring's own
    corners lie on several texture islands, so spreading them over the cap drags in the empty space between islands).
    -> the ring points before capping."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    uv = bm.loops.layers.uv.active
    cap = bm.faces.layers.int.get("vgac_cap") or bm.faces.layers.int.new("vgac_cap")
    ring_pts = [v.co[:] for v in bm.verts if v.is_boundary]
    for loop in _boundary_loops(bm):
        if len(loop) < 3:
            continue
        edge_faces = {f for v in loop for f in v.link_faces}
        big = max(edge_faces, key=lambda f: f.calc_area()) if edge_faces else None
        mat = big.material_index if big is not None else 0
        colour = None
        if uv is not None and big is not None:
            colour = sum((lp[uv].uv for lp in big.loops), big.loops[0][uv].uv * 0) / len(big.loops)
        try:
            f = bm.faces.new(loop)
        except ValueError:
            continue
        res = bmesh.ops.poke(bm, faces=[f])
        for g in res["faces"]:
            g[cap] = 1
            g.material_index = mat
            if colour is not None:
                for lp in g.loops:
                    lp[uv].uv = colour
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    return np.array(ring_pts, dtype=float).reshape(-1, 3)


def _round_caps(ob, axis, centre):  # pragma: no cover
    """A wheel's caps follow its round: where the tyre was fused to the body the cut leaves a
    hole in the tread, and a flat cap there shows once the wheel turns. Each cap's middle point goes out to its ring's
    distance from the axis, and the cap takes the colour of the nearest face of the wheel's own surface."""
    import bmesh
    from mathutils import Vector
    a = Vector(np.asarray(axis, dtype=float).tolist()).normalized()
    c = Vector(np.asarray(centre, dtype=float).tolist())
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    uv = bm.loops.layers.uv.active
    cap = bm.faces.layers.int.get("vgac_cap")
    if cap is None:
        bm.free()
        return
    own = [f for f in bm.faces if not f[cap] and not any(g[cap] for v in f.verts for g in v.link_faces)]
    for v in bm.verts:
        if not v.link_faces or not all(f[cap] for f in v.link_faces):
            continue  # not a cap's middle point
        ring = [e.other_vert(v) for e in v.link_edges]
        def split(p):
            rel = p - c
            t = rel.dot(a)
            return t, rel - a * t
        t, rad = split(v.co)
        want = sum(split(w.co)[1].length for w in ring) / max(len(ring), 1)
        if rad.length > 1e-9:
            v.co = c + a * t + rad.normalized() * want
        if uv is not None and own:
            near = min(own, key=lambda f: (f.calc_center_median() - v.co).length)
            colour = sum((lp[uv].uv for lp in near.loops), near.loops[0][uv].uv * 0) / len(near.loops)
            for f in v.link_faces:
                for lp in f.loops:
                    lp[uv].uv = colour
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _shape_or_fan(ob, wheel, row):
    """Shape the fills of a wheel. A failure there must not fail the step, since the fan already closes the hole: the mesh is
    written only once every fill is done, so it is left as it came, and the part's row says why."""
    try:
        _shape_caps(ob, wheel)
    except Exception as e:  # noqa: BLE001
        row["fan_kept"] = f"{type(e).__name__}: {e}"[:200]
        print(f"[moving parts] the fill of {row.get('node')} stays a fan: {row['fan_kept']}")


def _shape_caps(ob, wheel):  # pragma: no cover
    """The fill of a hole in a wheel's tyre follows the tyre's own outline (wheelfit.outline, Fill) instead of a fan of
    flat triangles. The fan stays where the outline does not show, and where every patch tried would have more folded, thin or empty
    triangles than the fan."""
    import bmesh
    from mathutils.geometry import delaunay_2d_cdt
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    cap = bm.faces.layers.int.get("vgac_cap")
    uv = bm.loops.layers.uv.active
    own = [f for f in bm.faces if cap is not None and not f[cap]]
    if not own:
        bm.free()
        return
    def corners(f):
        return [f.verts[k].co[:] for i in range(1, len(f.verts) - 1) for k in (0, i, i + 1)]
    tri = np.array([c for f in own for c in corners(f)], dtype=float).reshape(-1, 3, 3)
    mix = np.array([(1, 1, 1), (4, 1, 1), (1, 4, 1), (1, 1, 4), (3, 3, 0), (0, 3, 3), (3, 0, 3)], dtype=float)
    line = wheelfit.outline(np.einsum("kj,ijd->ikd", mix / mix.sum(axis=1)[:, None], tri).reshape(-1, 3), wheel)
    whole = sum(f.calc_area() for f in bm.faces)
    bm.verts.index_update()
    for v in [v for v in bm.verts if line is not None and v.link_faces and all(f[cap] for f in v.link_faces)]:
        fan = list(v.link_faces)
        after = {}
        for f in fan:
            lp = next(lp for lp in f.loops if lp.vert is v)
            after[lp.link_loop_next.vert] = lp.link_loop_next.link_loop_next.vert
        ring = [min(after, key=lambda x: x.index)]
        while len(ring) < len(after) and after.get(ring[-1]) not in (None, ring[0]):
            ring.append(after[ring[-1]])
        n = len(ring)
        if n != len(fan) or n < 4 or sum(f.calc_area() for f in fan) < wheelfit.SPECK * whole:
            continue
        pts = np.array([x.co[:] for x in ring], dtype=float)
        fill = wheelfit.Fill(pts, wheel, line)
        if not fill.fits:
            continue
        # with the wheel's own faces along the edge, so a fold at the seam counts too
        edges = [bm.edges.get((a, b)) for a, b in zip(ring, ring[1:] + ring[:1])]
        side = list(dict.fromkeys(f for e in edges if e is not None for f in e.link_faces if f not in fan))
        co = np.array([c for f in side for c in corners(f)], dtype=float).reshape(-1, 3)

        def judged(more, tri):
            pool = np.r_[pts, more, co]
            _, first, same = np.unique(np.round(pool, 9), axis=0, return_index=True, return_inverse=True)
            rows = np.r_[tri, np.arange(len(co)).reshape(-1, 3) + len(pts) + len(more)]
            return wheelfit.flaws(pool[first], same.reshape(-1)[rows])

        def facing(more, tri):
            pool = np.r_[pts, more]
            return np.cross(pool[tri[:, 1]] - pool[tri[:, 0]], pool[tri[:, 2]] - pool[tri[:, 0]]).sum(axis=0)
        old = np.array(v.co[:])[None], np.array([[n, i, (i + 1) % n] for i in range(n)])
        ways = []
        for k, (edge, _) in enumerate(fill.maps):
            q, more = fill.spread(k, min(60, len(own) // 25))
            both = [tuple(x) for x in np.r_[edge, q].tolist()]
            out = delaunay_2d_cdt(both, [], [list(range(n))], 1, 1e-7)
            if len(out[0]) == len(both) and all(len(o) == 1 for o in out[3]):  # the edge does not cross itself
                ways.append((more, np.array([[out[3][i][0] for i in f] for f in out[2]], dtype=int).reshape(-1, 3)))
        was = judged(*old)[0]
        for target, flat_fan, tri in fill.webs(old[0][0]):
            if facing(flat_fan, tri) @ facing(*old) < 0:
                tri = tri[:, ::-1]
            for start in (1.0, 0.8, 0.6, 0.4, 0.2):
                share = np.full(len(target), start)
                for _ in range(6):  # a point beside a fold or a thin triangle goes back towards the fan, until nothing is worse than it
                    more = flat_fan + share[:, None] * (target - flat_fan)
                    now, bad = judged(more, tri)
                    if all(x <= y for x, y in zip(now, was)):
                        ways.append((more, tri))
                        break
                    at = np.unique(tri[bad[:len(tri)]])
                    at = at[at >= n] - n
                    if not len(at) or not share[at].any():
                        break
                    share[at] = np.maximum(share[at] - 0.2, 0.0)
        best, pick = fill.apart(*old), None  # the one nearest to the outline, of those with no more wrong than the fan
        for more, new in ways:
            if facing(more, new) @ facing(*old) < 0:
                new = new[:, ::-1]
            if set(new.ravel().tolist()) != set(range(n + len(more))) or any(x > y for x, y in zip(judged(more, new)[0], was)):
                continue
            near = {(i, j) for t in new.tolist() for i, j in (t[:2], t[1:], t[::2]) if max(i, j) < n and abs(i - j) not in (1, n - 1)}
            if any(bm.edges.get((ring[i], ring[j])) for i, j in near):
                continue  # it would share an edge with faces that are there already
            d = fill.apart(more, new)
            if d < best:
                best, pick = d, (more, new)
        if pick is None:
            continue
        more, new = pick
        mat, smooth = fan[0].material_index, sum(f.smooth for f in side) * 2 > len(side)
        colour = None if uv is None else fan[0].loops[0][uv].uv.copy()
        bmesh.ops.delete(bm, geom=[v], context="VERTS")
        verts = ring + [bm.verts.new(x) for x in more.tolist()]
        for t in new.tolist():
            f = bm.faces.new([verts[i] for i in t])
            f[cap], f.material_index, f.smooth = 1, mat, smooth
            if colour is not None:
                for lp in f.loops:
                    lp[uv].uv = colour
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _slice(ob, wheel, region):  # pragma: no cover
    """Cut the mesh's faces along the flat ends of a wheel's region, within its rim (the rest of the model is not touched)."""
    import bmesh
    from mathutils import Vector
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    c, a = np.asarray(wheel["centre"], dtype=float), np.asarray(wheel["axis"], dtype=float)
    for key in ("lo", "hi", "lo2", "hi2"):
        t = region[key]
        if key in ("lo2", "hi2") and t == region[key[:2]]:
            continue
        bm.verts.ensure_lookup_table()
        co = np.array([v.co[:] for v in bm.verts], dtype=float) - c
        along = co @ a
        near = np.linalg.norm(co - np.outer(along, a), axis=1) <= region["rim"]
        fs = [f for f in bm.faces if any(near[v.index] for v in f.verts)
              and min(along[v.index] for v in f.verts) < t < max(along[v.index] for v in f.verts)]
        if not fs:
            continue
        geom = list({v for f in fs for v in f.verts}) + list({e for f in fs for e in f.edges}) + fs
        bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=Vector((c + a * t).tolist()), plane_no=Vector(a.tolist()))
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
        bm.verts.index_update()
    if wheel.get("guard"):  # a mudguard joined to the tyre is parted from it along the tyre's round
        _part_round(bm, c, a, region)
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()


def _part_round(bm, c, a, region, turns=64):  # pragma: no cover
    """Cut the faces that cross the rim (the distance from the axle a wheel ends at), a chord of the round at a time."""
    import bmesh
    from mathutils import Vector
    f1 = np.cross(a, (0.0, 0.0, 1.0))
    f1 /= np.linalg.norm(f1)
    f2 = np.cross(f1, a)
    for k in range(turns):
        th = 2 * np.pi * (k + 0.5) / turns
        u = f1 * np.cos(th) + f2 * np.sin(th)
        bm.verts.ensure_lookup_table()
        bm.verts.index_update()
        rel = np.array([v.co[:] for v in bm.verts], dtype=float) - c
        t, d = rel @ a, rel @ u
        off = np.abs(rel @ np.cross(a, u))
        ok = (t >= region["lo"] - 1e-6) & (t <= region["hi"] + 1e-6) & (d > 0) & (off <= 1.05 * np.tan(np.pi / turns) * region["rim"])
        fs = [f for f in bm.faces if any(ok[v.index] for v in f.verts) and min(d[v.index] for v in f.verts) < region["rim"] < max(d[v.index] for v in f.verts)]
        if fs:
            geom = list({v for f in fs for v in f.verts}) + list({e for f in fs for e in f.edges}) + fs
            bmesh.ops.bisect_plane(bm, geom=geom, dist=1e-7, plane_co=Vector((c + u * region["rim"]).tolist()), plane_no=Vector(u.tolist()))
            bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])


def _boundary_loops(bm):  # pragma: no cover
    """Each opening's edge as an ordered list of vertices."""
    left = {e for e in bm.edges if e.is_boundary}
    loops = []
    while left:
        e = left.pop()
        loop = [e.verts[0], e.verts[1]]
        while True:
            v = loop[-1]
            nxt = next((x for x in v.link_edges if x in left), None)
            if nxt is None:
                break
            left.discard(nxt)
            w = nxt.other_vert(v)
            if w is loop[0]:
                break
            if w in loop:  # two openings that touch at one point are two loops
                k = loop.index(w)
                loops.append(loop[k:])
                del loop[k + 1:]
                continue
            loop.append(w)
        loops.append(loop)
    return loops


def _extrude_back(me, axis, depth):  # pragma: no cover
    """A drawer's sides: its capped back moves back by depth (against axis), the sides follow it."""
    import bmesh
    from mathutils import Vector
    if depth <= 0:
        return
    bm = bmesh.new()
    bm.from_mesh(me)
    cap = bm.faces.layers.int.get("vgac_cap")
    faces = [f for f in bm.faces if cap is not None and f[cap]]
    if faces:
        res = bmesh.ops.extrude_face_region(bm, geom=faces)
        verts = [g for g in res["geom"] if isinstance(g, bmesh.types.BMVert)]
        bmesh.ops.translate(bm, verts=verts, vec=Vector((-np.asarray(axis) * depth).tolist()))
        bmesh.ops.delete(bm, geom=faces, context="FACES")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()


def _edges(ob):  # pragma: no cover
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    out = {"open_edges": sum(1 for e in bm.edges if e.is_boundary),
           "folded_edges": sum(1 for e in bm.edges if not e.is_manifold and not e.is_boundary),
           "faces": len(bm.faces)}
    bm.free()
    return out


def _clips(mov, kind, sign, amount, open_at_rest, part):  # pragma: no cover
    """The moving node's actions, each in its own NLA track named after the clip (the glTF export joins tracks of one
    name across nodes into one animation). -> [{name, loop, frame_start, frame_end, frames, seconds, hold_last,
    in_place, part, kind}]."""
    import bpy
    mov.animation_data_create()
    path, index = ("location", 2) if kind == "slide" else ("rotation_euler", 2)
    value = sign * (amount if kind == "slide" else float(np.radians(amount)))
    if kind == "spin":
        plan = [(f"{part}_spin", [(0, 0.0), (FPS, value)], True)]
    elif open_at_rest:  # the model shows it open: shut is the far end
        plan = [(f"{part}_close", [(0, 0.0), (FPS, value)], False), (f"{part}_open", [(0, value), (FPS, 0.0)], False)]
    else:
        plan = [(f"{part}_open", [(0, 0.0), (FPS, value)], False), (f"{part}_close", [(0, value), (FPS, 0.0)], False)]
    rows = []
    for clip, keys, loop in plan:
        act = bpy.data.actions.new(f"{clip}|{mov.name}")
        mov.animation_data.action = act
        for frame, v in keys:
            vec = list(getattr(mov, path))
            vec[index] = v
            setattr(mov, path, vec)
            mov.keyframe_insert(data_path=path, index=index, frame=frame)
        for fc in _fcurves(act):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR" if loop else "BEZIER"
        mov.animation_data.action = None
        track = mov.animation_data.nla_tracks.new()
        track.name = clip
        strip = track.strips.new(clip, 0, act)
        if hasattr(strip, "action_slot") and len(getattr(act, "slots", [])) > 0:
            strip.action_slot = act.slots[0]
        strip.extrapolation = "NOTHING"
        rows.append({"name": clip, "loop": loop, "frame_start": 0, "frame_end": FPS, "frames": FPS + 1,
                     "seconds": 1.0, "hold_last": not loop, "in_place": True, "part": part, "kind": kind})
    setattr(mov, path, [0.0, 0.0, 0.0])
    return rows


# Hover. The loop is hover_loop_frames long (LOOP_FRAMES at the middle speed); each motion's period is that length over a
# whole number, so every motion, and any mix of them, repeats exactly at the end of the loop. The names are Blender's
# axes, z up: bob_x side to side, bob_y forward and back, bob_z up and down (the exported file turns z up into Unity's
# y up, so the motion looks the same there).
LOOP_FRAMES = 60  # two seconds at FPS, at the middle speed
HOVER_STEP = 2  # keys every 2 frames: smooth enough for the faster periods, linear between keys
HOVER_MOTIONS = ("bob_x", "bob_y", "bob_z", "tilt")  # each 0 to 1; "circle" and "speed" are stored beside them
SPEED_START = 0.5  # the middle speed: the LOOP_FRAMES loop
BOB_REACH = 0.05  # each bob at full slider, as a share of the asset's size
TILT_DEG = 5.0  # rocking in place at full slider, degrees of roll (pitch gets half)
LEAN_DEG = 5.0  # the lean into level motion at full tilt slider, degrees


def hover_settings(values):
    """the four sliders clamped to 0..1 (missing ones 0), the circle tick and the speed (0..1, missing is the middle)."""
    out = {m: max(0.0, min(1.0, float(values.get(m, 0.0)))) for m in HOVER_MOTIONS}
    out["circle"] = bool(values.get("circle", False))
    out["speed"] = max(0.0, min(1.0, float(values.get("speed", SPEED_START))))
    return out


def hover_loop_frames(speed=SPEED_START):
    """The loop's length in frames: speed 0 is half speed (twice LOOP_FRAMES), 1 double speed (half of it), even steps
    between on a doubling scale. Rounded to a whole number of HOVER_STEP pairs, so the half-loop period is whole and the
    last key lands on the loop's end."""
    factor = 2.0 ** (2.0 * float(speed) - 1.0)
    unit = 2 * HOVER_STEP
    return max(unit, unit * int(round(LOOP_FRAMES / factor / unit)))


def hover_circles(values):
    """True when the object goes round: the tick is on and both level bobs have a value."""
    return bool(values.get("circle")) and values.get("bob_x", 0.0) > 0 and values.get("bob_y", 0.0) > 0


def hover_period(motion, circle=False, loop=LOOP_FRAMES):
    """The motion's period in frames: half the loop, except the two level bobs of a circle, which take the whole loop
    (a slow circle)."""
    return loop if circle and motion in ("bob_x", "bob_y") else loop // 2


def hover_keys(values, size):
    """the hover's keys as (frame, (x, y, z) location, (x, y) rotation) in Blender units, one per HOVER_STEP frames from
    0 to the loop's end (hover_loop_frames). values: {bob_x, bob_y, bob_z, tilt} each 0 to 1, circle and speed. Every
    motion starts at the rest place (frame 0), and the last key is the first pose again, so the clip loops without a
    jump. In a circle bob_x runs a quarter turn ahead of bob_y (an oval when they differ). Tilt rocks in place and also
    leans the object the way it is travelling on the level."""
    v = hover_settings(values)
    circle = hover_circles(v)
    loop = hover_loop_frames(v["speed"])
    side, depth, rise = (v[m] * BOB_REACH * size for m in ("bob_x", "bob_y", "bob_z"))
    rock = np.radians(v["tilt"] * TILT_DEG)
    lean = np.radians(v["tilt"] * LEAN_DEG)
    keys = []
    for frame in range(0, loop + 1, HOVER_STEP):
        ph = {m: 2.0 * np.pi * frame / hover_period(m, circle, loop) for m in HOVER_MOTIONS}
        # x and its direction of travel: a swing about the rest place, or the circle's half that starts at rest
        x = side * ((np.cos(ph["bob_x"]) - 1.0) if circle else np.sin(ph["bob_x"]))
        x_way = -np.sin(ph["bob_x"]) if circle else np.cos(ph["bob_x"])
        y = depth * np.sin(ph["bob_y"])
        y_way = np.cos(ph["bob_y"])
        z = rise * 0.5 * (1.0 - np.cos(ph["bob_z"]))  # rises from rest and comes back down: never below rest
        rot_x = rock * np.sin(ph["tilt"])
        rot_y = 0.5 * rock * np.sin(ph["tilt"])  # the rock starts level: both zero at frame 0
        if v["bob_x"] > 0:
            rot_y += lean * x_way
        if v["bob_y"] > 0:
            rot_x += -lean * y_way
        keys.append((frame, (float(x), float(y), float(z)), (float(rot_x), float(rot_y))))
    return keys


def hover_clip_lengths(values):
    """the clip's length in frames and each motion's period (for the loop test and the report)."""
    v = hover_settings(values)
    circle = hover_circles(v)
    loop = hover_loop_frames(v["speed"])
    return {"frames": loop, "periods": {m: hover_period(m, circle, loop) for m in HOVER_MOTIONS if v[m] > 0}}


def _hover_clip(root, values, size):  # pragma: no cover
    """the whole object's hover as a looping clip on the root empty (hover_keys). -> the clip row (the clips.json
    form)."""
    import bpy

    root.animation_data_create()
    act = bpy.data.actions.new(f"hover|{root.name}")
    root.animation_data.action = act
    for frame, loc, rot in hover_keys(values, size):
        root.location = loc
        root.rotation_euler = (rot[0], rot[1], 0.0)
        root.keyframe_insert(data_path="location", index=0, frame=frame)
        root.keyframe_insert(data_path="location", index=1, frame=frame)
        root.keyframe_insert(data_path="location", index=2, frame=frame)
        root.keyframe_insert(data_path="rotation_euler", index=0, frame=frame)
        root.keyframe_insert(data_path="rotation_euler", index=1, frame=frame)
    for fc in _fcurves(act):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    root.animation_data.action = None
    track = root.animation_data.nla_tracks.new()
    track.name = "hover"
    strip = track.strips.new("hover", 0, act)
    if hasattr(strip, "action_slot") and len(getattr(act, "slots", [])) > 0:
        strip.action_slot = act.slots[0]
    strip.extrapolation = "NOTHING"
    root.location = (0.0, 0.0, 0.0)
    root.rotation_euler = (0.0, 0.0, 0.0)
    loop = hover_loop_frames(hover_settings(values)["speed"])
    return {"name": "hover", "loop": True, "frame_start": 0, "frame_end": loop, "frames": loop + 1,
            "seconds": loop / FPS, "hold_last": False, "in_place": True, "part": "hover", "kind": "hover"}


def _fcurves(act):  # pragma: no cover
    """An action's curves (Blender 5 keeps them in layered channel bags)."""
    if hasattr(act, "fcurves") and len(getattr(act, "fcurves", [])):
        return list(act.fcurves)
    out = []
    for layer in getattr(act, "layers", []):
        for strip in layer.strips:
            for bag in getattr(strip, "channelbags", []):
                out.extend(bag.fcurves)
    return out


if __name__ == "__main__":  # pragma: no cover
    main()
