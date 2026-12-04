"""A hinged lid on a level seam, made hollow (blender/moving_parts.py).

The 3D build gives one closed solid, so a lid cut from it would open onto a flat plug. For a lid the model is instead cut
flat on its seam height, and both halves are given an inside: a flat rim round the cut, walls down to a flat floor in the
body, walls up to a ceiling under the lid's outer surface in the lid (a lid too thin for that gets a flat underside).
The outside is not moved: the cut adds points on it and every original point stays.

The inside needs colour. Its faces are cut on a grid so that each fits inside one cell, and every cell is mapped onto
one small square found in the free space of the texture (mirrored from cell to cell, so a pattern in the square repeats
without a visible join and as sharply as the outside). The square is painted by vgac/innerpaint.py from the plan this
returns.

Everything above the Blender section is plain numpy so the backend tests can run it without Blender. Z is up.
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import uvfit  # noqa: E402

BINS = 100  # the height profile's bins
LEVEL = 0.35  # a crease edge is near level when its rise is at most this share of its length
CREASE_MIN = math.radians(12)  # a flatter fold is not a groove
SLICES = 24  # turn slices round the middle: a seam runs all round, so its groove shows in nearly all of them
GROOVE_COVER, GROOVE_SPAN = 0.9, (0.40, 0.88)  # an all-round groove, and the heights it may be at (shares of the height)
PART_COVER, PART_SPAN = 0.6, (0.25, 0.88)  # a groove broken by bands across the lid
RING_SHARE = 0.3  # the share of the found lid's weld ring at one height that makes it a level seam
RING_SPAN = (0.3, 0.88)
LID_SHARE = (0.10, 0.65)  # the lid's height as a share of the object's
SECTION_AREA = 0.4  # the cut section covers at least this share of the object's footprint box ...
SECTION_SPAN = 0.7  # ... and spans at least this share of its width and of its depth: a lid, not a hatch in a larger top
HOLLOW_SHARE = 0.25  # a second loop this large against the main one: the model already has an inside at the seam
WALL = 0.035  # the wall's thickness as a share of the object's size
DEEP = 2.0  # a body or lid needs at least this many walls of depth to be given walls
POINT_TOL = 0.03  # a point placed on the lid may lie this share of the size under the seam
TILE_MIN, TILE_MAX = 0.3, 0.5  # the texture cell on the model, as shares of the size
SQUARE_RES = 1024  # the free-space search grid
SQUARE_GAP = 3  # cells kept clear round the model's own texture pieces
INNER_CELLS_MIN, RIM_CELLS_MIN = 24, 12
GUTTER = 4.0 / 2048.0  # the painted margin round a texture square, kept outside the mapped part (UV units)
SAMPLES = 3000
# An asset whose look and platform aim at this many triangles or fewer gets the lean inside: the same shape in far fewer
# faces (walls in one course on a coarser outline, no points inside the ceiling) and plain, so it needs no cell cuts.
LEAN_BUDGET = 3000
LEAN_STRAIGHT = 0.5  # the share of a wall by which the lean outline's sides may be straightened
# Where the surface crosses itself at the cut level the rim cannot be closed; the level is then moved by these shares of
# the size, in turn.
NUDGES = (0.0, 0.003, -0.003, 0.006, -0.006)


# ---------------------------------------------------------------------------------------------------------------- numpy
def lid_names(name):
    """True for a part name that is a lid."""
    words = "".join(ch.lower() if ch.isalnum() else " " for ch in str(name)).split()
    return any(w in ("lid", "lids") for w in words)


def crease_profile(co, faces):
    """Near-level inward folds by height. co: welded points (V, 3); faces: (F, 3). -> (crease, cover, z0, height):
    per height bin the folds' summed length times sharpness, and the share of the turn slices round the middle that
    hold one."""
    co = np.asarray(co, dtype=float)
    f = np.asarray(faces, dtype=int)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    z0, height = float(co[:, 2].min()), float(np.ptp(co[:, 2]))
    mid = (co[:, :2].max(0) + co[:, :2].min(0)) / 2.0
    a, b, c = co[f[:, 0]], co[f[:, 1]], co[f[:, 2]]
    fn = np.cross(b - a, c - a)
    fn /= np.maximum(np.linalg.norm(fn, axis=1), 1e-12)[:, None]
    fc = (a + b + c) / 3.0
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    fid = np.tile(np.arange(len(f)), 3)
    order = np.lexsort((e[:, 1], e[:, 0]))
    e, fid = e[order], fid[order]
    pair = np.where(np.all(e[1:] == e[:-1], axis=1))[0]
    f1, f2, e = fid[pair], fid[pair + 1], e[pair]
    d = co[e[:, 1]] - co[e[:, 0]]
    length = np.linalg.norm(d, axis=1)
    angle = np.arccos(np.clip(np.einsum("ij,ij->i", fn[f1], fn[f2]), -1.0, 1.0))
    inward = np.einsum("ij,ij->i", fn[f1], fc[f2] - co[e[:, 0]]) > 1e-7
    keep = (length > 1e-9) & (np.abs(d[:, 2]) <= LEVEL * np.maximum(length, 1e-12)) & (angle >= CREASE_MIN) & inward
    m = (co[e[keep, 0]] + co[e[keep, 1]]) / 2.0
    k = np.clip(((m[:, 2] - z0) / max(height, 1e-12) * BINS).astype(int), 0, BINS - 1)
    crease = np.zeros(BINS)
    np.add.at(crease, k, length[keep] * np.minimum(angle[keep] / (np.pi / 2), 1.0))
    turn = np.arctan2(m[:, 1] - mid[1], m[:, 0] - mid[0])
    s = ((turn + np.pi) / (2 * np.pi) * SLICES).astype(int) % SLICES
    seen = np.zeros((BINS, SLICES), dtype=bool)
    seen[k, s] = True
    return crease, seen.sum(1) / SLICES, z0, height


def ring_height(co, faces, piece, size, up=2):
    """The commonest height of the ring where the found lid meets the body, in bins of 1% of the size. piece: the lid's
    welded points; a face with two or more corners in it is the lid's. -> (height, share of the ring there), or None
    without a ring."""
    faces = np.asarray(faces, dtype=int)
    lid = piece[faces].sum(axis=1) >= 2
    ring = np.intersect1d(np.unique(faces[lid]), np.unique(faces[~lid]))
    if len(ring) < 3:
        return None
    z = np.asarray(co)[ring, up]
    bins = np.floor(z / (0.01 * size)).astype(int)
    vals, counts = np.unique(bins, return_counts=True)
    count_of = dict(zip(vals.tolist(), counts.tolist()))
    two = counts + np.array([count_of.get(v + 1, 0) for v in vals.tolist()])
    k = int(np.argmax(two))
    sel = (bins == vals[k]) | (bins == vals[k] + 1)
    return float(z[sel].mean()), float(two[k] / len(ring))


def seam_height(co, faces, ring=None):
    """The level a lid opens at. In order: the strongest groove that runs all round; the level of the found lid's own
    weld ring (ring: ring_height), when enough of it is level; the strongest groove that runs most of the way round (a
    lid with bands across it). -> (z, how), or None."""
    crease, cover, z0, height = crease_profile(co, faces)
    share = (np.arange(BINS) + 0.5) / BINS

    def best(need, span):
        ok = (cover >= need) & (share >= span[0]) & (share <= span[1]) & (crease > 0)
        if not ok.any():
            return None
        k = int(np.argmax(np.where(ok, crease, -1.0)))
        return z0 + share[k] * height

    z = best(GROOVE_COVER, GROOVE_SPAN)
    if z is not None:
        return float(z), "a groove all round"
    if ring is not None and ring[1] >= RING_SHARE and RING_SPAN[0] <= (ring[0] - z0) / max(height, 1e-12) <= RING_SPAN[1]:
        return float(ring[0]), "the level of the lid's edge"
    z = best(PART_COVER, PART_SPAN)
    if z is not None:
        return float(z), "a groove most of the way round"
    return None


def area2(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def points_inside(pts, loops):
    """Which points lie inside the section drawn by the closed loops (an odd number of them round it: holes count)."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    odd = np.zeros(len(pts), dtype=bool)
    for loop in loops:
        a, b = loop, np.roll(loop, -1, axis=0)
        for i in range(0, len(a), 128):
            p, q = a[i:i + 128], b[i:i + 128]
            y = pts[:, 1:2]
            dy = np.where(q[:, 1] - p[:, 1] == 0, 1e-18, q[:, 1] - p[:, 1])
            cross = ((p[:, 1] > y) != (q[:, 1] > y)) & (pts[:, 0:1] < (q[:, 0] - p[:, 0]) * (y - p[:, 1]) / dy + p[:, 0])
            odd ^= (cross.sum(1) % 2).astype(bool)
    return odd


def distance_to(pts, loops):
    """Each point's distance to the nearest edge of the closed loops."""
    pts = np.asarray(pts, dtype=float).reshape(-1, 2)
    out = np.full(len(pts), np.inf)
    for loop in loops:
        a, b = loop, np.roll(loop, -1, axis=0)
        for i in range(0, len(a), 64):
            p, ab = a[i:i + 64], b[i:i + 64] - a[i:i + 64]
            t = np.clip(((pts[:, None, :] - p[None]) * ab[None]).sum(2) / np.maximum((ab * ab).sum(1), 1e-18)[None], 0, 1)
            out = np.minimum(out, np.linalg.norm(p[None] + ab[None] * t[..., None] - pts[:, None, :], axis=2).min(1))
    return out


def _largest_blob(mask):
    seen = np.zeros_like(mask)
    best = []
    h, w = mask.shape
    for y, x in zip(*np.nonzero(mask)):
        if seen[y, x]:
            continue
        stack, blob = [(y, x)], []
        seen[y, x] = True
        while stack:
            cy, cx = stack.pop()
            blob.append((cy, cx))
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        if len(blob) > len(best):
            best = blob
    out = np.zeros_like(mask)
    for y, x in best:
        out[y, x] = True
    return out


def _outer_contour(mask):
    """The outline of a blob of cells, as corner points (x, y) of the cell grid, counter-clockwise."""
    pad = np.pad(mask, 1)
    nxt = {}
    for y, x in zip(*np.nonzero(pad)):
        # directed cell sides that border an empty cell, with the cell on the left
        for ok, a, b in ((not pad[y - 1, x], (x, y), (x + 1, y)), (not pad[y, x + 1], (x + 1, y), (x + 1, y + 1)),
                         (not pad[y + 1, x], (x + 1, y + 1), (x, y + 1)), (not pad[y, x - 1], (x, y + 1), (x, y))):
            if ok:
                nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        start = next(iter(nxt))
        loop, cur = [], start
        while cur in nxt:
            loop.append(cur)
            step = nxt[cur].pop()
            if not nxt[cur]:
                del nxt[cur]
            cur = step
            if cur == start:
                break
        loops.append(np.array(loop, dtype=float) - 1.0)
    return max(loops, key=lambda p: area2(p))


def _thin(pts, tol):
    """Douglas-Peucker on an open line."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.linalg.norm(ab)
    d = np.linalg.norm(pts - a, axis=1) if n < 1e-12 else np.abs(ab[0] * (pts[:, 1] - a[1]) - ab[1] * (pts[:, 0] - a[0])) / n
    i = int(np.argmax(d))
    if d[i] <= tol:
        return np.array([a, b])
    return np.vstack([_thin(pts[:i + 1], tol)[:-1], _thin(pts[i:], tol)])


def simplify_loop(p, tol):
    far = int(np.argmax(np.linalg.norm(p - p[0], axis=1)))
    first = int(np.argmax(np.linalg.norm(p - p[far], axis=1)))
    q = np.roll(p, -first, axis=0)
    far = (far - first) % len(p)
    if far == 0:
        return p
    return np.vstack([_thin(q[:far + 1], tol)[:-1], _thin(np.vstack([q[far:], q[:1]]), tol)[:-1]])


def densify(p, step):
    out = []
    for k in range(len(p)):
        a, b = p[k], p[(k + 1) % len(p)]
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * s / n for s in range(n)]
    return np.array(out)


def inner_outline(loops, wall):
    """The inside of the walls on the cut: the largest connected area of the section at least `wall` from every edge
    of it (so a latch or a lip narrower than two walls drops out), with straightened sides. loops: the section's closed
    loops (n, 2), holes among them. -> counter-clockwise (m, 2), or None when no such area is left."""
    loops = [np.asarray(p, dtype=float) for p in loops]
    allp = np.vstack(loops)
    cell = wall / 8.0
    lo = allp.min(0) - cell
    n = np.ceil((allp.max(0) - lo) / cell).astype(int) + 2
    if n[0] * n[1] > 4_000_000:
        return None
    gx, gy = np.meshgrid(lo[0] + cell * (np.arange(n[0]) + 0.5), lo[1] + cell * (np.arange(n[1]) + 0.5))
    pts = np.c_[gx.ravel(), gy.ravel()]
    mask = points_inside(pts, loops)
    mask[mask] = distance_to(pts[mask], loops) >= wall
    mask = mask.reshape(gx.shape)
    if mask.sum() < 16:
        return None
    ring = lo + cell * _outer_contour(_largest_blob(mask))
    for tol in (0.3, 0.2, 0.12, 0.0):
        out = simplify_loop(ring, tol * wall) if tol else ring
        if len(out) >= 3 and distance_to(densify(out, cell), loops).min() >= 0.55 * wall:
            return out
    return None


def section_fits(loops, lo, hi):
    """True when the cut section is a lid's: wide and large against the object's footprint box (lo, hi: its (x, y)
    bounds)."""
    if not loops:
        return False
    main = max(loops, key=lambda p: abs(area2(p)))
    box = np.maximum(np.asarray(hi) - np.asarray(lo), 1e-9)
    return bool(abs(area2(main)) >= SECTION_AREA * box[0] * box[1] and (np.ptp(main, axis=0) >= SECTION_SPAN * box).all())


def already_hollow(loops):
    """True when the cut section is a ring: the model has an inside of its own there (a cup, an open box)."""
    areas = sorted((abs(area2(p)) for p in loops), reverse=True)
    return len(areas) > 1 and areas[1] >= HOLLOW_SHARE * areas[0]


def largest_square(taken):
    """The largest empty square of a bool grid. -> (column, row, side) in cells; side 0 when the grid is full."""
    h, w = taken.shape
    run = np.zeros(w + 1, dtype=int)
    best = (0, 0, 0)
    for y in range(h):
        prev_diag = 0
        row = taken[y]
        for x in range(w):
            above = run[x + 1]
            run[x + 1] = 0 if row[x] else 1 + min(above, run[x], prev_diag)
            prev_diag = above
            if run[x + 1] > best[2]:
                best = (x + 1 - run[x + 1], y + 1 - run[x + 1], int(run[x + 1]))
    return best


def texture_squares(uv_tris):
    """Two empty squares of the texture for the inside and the rim, as UV rectangles (u0, v0, side) of their mapped
    part (a painted gutter lies round each). uv_tris: (n, 3, 2). -> (inner, rim), or None when there is no room."""
    taken = uvfit.grow(uvfit.rasterise_tris(uv_tris, SQUARE_RES), SQUARE_GAP)
    out = []
    for need in (INNER_CELLS_MIN, RIM_CELLS_MIN):
        x, y, s = largest_square(taken)
        if s < need:
            break
        taken[y:y + s, x:x + s] = True
        side = s / SQUARE_RES - 2 * GUTTER
        out.append((x / SQUARE_RES + GUTTER, 1.0 - (y + s) / SQUARE_RES + GUTTER, side))
    if not out:
        return None
    return out[0], out[-1]


def tile_size(uv_tris, area3d, side, size):
    """The cell on the model one texture square covers, so the inside is about as sharp as the outside."""
    a, b, c = uv_tris[:, 0], uv_tris[:, 1], uv_tris[:, 2]
    uv_area = 0.5 * np.abs((b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0]))
    per_metre = math.sqrt(max(float(uv_area.sum()), 1e-12) / max(float(area3d), 1e-12))
    return float(np.clip(side / per_metre, TILE_MIN * size, TILE_MAX * size))


def cell_uv(corners, normal, tile, square):
    """Texture coordinates for one face that lies inside one cell: the two axes across its normal, mirrored in every
    other cell. corners: (n, 3); square: (u0, v0, side). -> (n, 2)."""
    corners = np.asarray(corners, dtype=float)
    axes = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[int(np.argmax(np.abs(normal)))]
    out = np.zeros((len(corners), 2))
    for j, a in enumerate(axes):
        c = corners[:, a] / tile
        k = math.floor(float(c.mean()))
        t = np.clip(c - k, 0.0, 1.0)
        out[:, j] = square[j] + (1.0 - t if k % 2 else t) * square[2]
    return out


# -------------------------------------------------------------------------------------------------------------- Blender
class NotHollow(Exception):
    """This lid cannot be made hollow; the reason, in the report. The caller cuts it as before."""


RIM_OPEN = "the rim could not be closed"


def section_loops(bm, z):  # pragma: no cover
    """The boundary loops of bm that lie on the level z, as lists of vertices."""
    seen, loops = set(), []
    flat = {e for e in bm.edges if e.is_boundary and all(abs(v.co.z - z) < 1e-5 for v in e.verts)}
    for start in flat:
        if start in seen:
            continue
        loop, v, e = [], start.verts[0], start
        while True:
            seen.add(e)
            loop.append(v)
            v = e.other_vert(v)
            more = [x for x in v.link_edges if x in flat and x not in seen]
            if not more:
                break
            e = more[0]
        if len(loop) >= 3:
            loops.append(loop)
    return loops


def cut_level(me, z):  # pragma: no cover
    """Split me's edges and faces on the level z (nothing is moved or removed)."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1),
                           dist=1e-6)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.to_mesh(me)
    bm.free()
    me.update()


def preview(me, z):  # pragma: no cover
    """The section's loops (n, 2) of a closed mesh at z, without changing it."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(me)
    bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1),
                           dist=1e-6, clear_outer=True)
    loops = [np.array([v.co[:2] for v in loop]) for loop in section_loops(bm, z)]
    bm.free()
    return loops


def _fill(bm, loops, keep, pts=(), height=None):  # pragma: no cover
    """Triangles filling between closed rings of vertices (constraints), with extra inner points, keeping those whose
    middle `keep` accepts. -> new faces."""
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt
    verts = [v for loop in loops for v in loop]
    co2 = [Vector((v.co.x, v.co.y)) for v in verts] + [Vector((float(x), float(y))) for x, y in pts]
    edges, off = [], 0
    for loop in loops:
        edges += [(off + i, off + (i + 1) % len(loop)) for i in range(len(loop))]
        off += len(loop)
    out_v, _, tris, orig, _, _ = delaunay_2d_cdt(co2, edges, [], 0, 1e-7)
    ov = np.array([v[:] for v in out_v])
    tris = [t for t, k in zip(tris, keep(np.array([ov[list(t)].mean(0) for t in tris]))) if k] if tris else []
    made = {}

    def vert(i):
        o = orig[i]
        if o and o[0] < len(verts):
            return verts[o[0]]
        if i not in made:
            x, y = float(ov[i][0]), float(ov[i][1])
            made[i] = bm.verts.new((x, y, height(x, y)))
        return made[i]

    faces = []
    for t in tris:
        try:
            faces.append(bm.faces.new([vert(i) for i in t]))
        except ValueError:
            pass
    return faces


def build(ob, z, lid, closed, wall, size, lean=False, cap_layer="vgac_cap", new_layer="vgac_inner"):  # pragma: no cover
    """Give one cut half its rim and inside. ob: the body (lid False) or the lid, open on the level z; closed: a BVH
    tree of the whole closed model; new faces are tagged 1 rim, 2 wall, 3 floor or ceiling, and as caps. -> {"ring":
    the section's points, "depth": how far the inside goes from the seam}. NotHollow when this half cannot be built."""
    import bmesh
    from mathutils import Vector
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    for name in (new_layer, cap_layer):  # make both first: adding a layer drops handles to earlier ones
        if bm.faces.layers.int.get(name) is None:
            bm.faces.layers.int.new(name)
    tag, cap = bm.faces.layers.int[new_layer], bm.faces.layers.int[cap_layer]
    loops = section_loops(bm, z)
    if not loops:
        bm.free()
        raise NotHollow("no opening at the seam")
    flat = [np.array([v.co[:2] for v in loop]) for loop in loops]
    main = max(range(len(loops)), key=lambda i: abs(area2(flat[i])))
    outline = inner_outline(flat, wall)
    if outline is None:
        bm.free()
        raise NotHollow("the opening is too narrow for walls")
    outline = simplify_loop(outline, LEAN_STRAIGHT * wall) if lean else densify(outline, 0.16 * size)
    middle = outline.mean(0)

    def ray(x, y, up):
        hit = closed.ray_cast(Vector((x, y, z + (1e-4 if up else -1e-4))), Vector((0, 0, 1 if up else -1)))
        return None if hit[0] is None else float(hit[0].z)

    def clearance(p):
        loc, nrm, _, dist = closed.find_nearest(Vector(p))
        if loc is None:
            return -1.0
        return dist if (Vector(p) - loc).dot(nrm) < 0 else -dist

    # how far the inside can go is read over the middle of the section: near the edge a groove or a lip in the outer
    # surface would pull the whole floor or ceiling up to it, so there the walls step inward instead
    step = 0.06 * size
    gx, gy = np.meshgrid(np.arange(outline[:, 0].min(), outline[:, 0].max(), step),
                         np.arange(outline[:, 1].min(), outline[:, 1].max(), step))
    grid = np.c_[gx.ravel(), gy.ravel()]
    middle_pts = grid[points_inside(grid, [outline]) & (distance_to(grid, [outline]) > 3 * wall)] if len(grid) else grid
    if not len(middle_pts):
        middle_pts = np.vstack([outline, middle[None]])
    hits = [h for h in (ray(x, y, lid) for x, y in middle_pts) if h is not None]
    if not hits:
        bm.free()
        raise NotHollow("no surface beyond the seam")
    if lid:
        top = float(np.median(hits)) - wall
        thin = top + wall - z < DEEP * wall

        def far(x, y):
            h = ray(x, y, True)
            return max((h if h is not None else z) - wall, z + 0.5 * wall)

        def reaches(h):  # a column that stops far short of the ceiling stands under a ledge
            return h >= z + 0.6 * (top - z)
    else:
        thin = False
        floor = max(hits) + wall
        if z - floor < DEEP * wall:
            bm.free()
            raise NotHollow("too shallow under the seam")

        def far(x, y):
            return floor

        def reaches(h):
            return True

    def column(x, y):
        """Where the wall under one outline point goes: how far in from the outline, and how high it ends."""
        start = np.array([x, y])
        inward = middle - start
        inward /= max(np.linalg.norm(inward), 1e-9)
        p = start
        for k in range(40):
            p = start + inward * k * 0.25 * wall
            end = far(p[0], p[1])
            mid = (z + end) / 2.0
            checks = [((start[0] + p[0]) / 2, (start[1] + p[1]) / 2, (z + mid) / 2), (p[0], p[1], mid),
                      (p[0], p[1], (mid + end) / 2), (p[0], p[1], end)]
            if reaches(end) and all(clearance(c) >= 0.45 * wall for c in checks):
                break
        return p, far(p[0], p[1])

    new = []
    if thin:  # a flat lid: one level underside
        new = [(f, 3) for f in _fill(bm, loops, lambda c: points_inside(c, flat), height=lambda x, y: z)]
        depth = 0.0
    else:
        inner = [bm.verts.new((float(x), float(y), z)) for x, y in outline]
        # loops of the section inside the walls (a post, a hole through a latch) get their own level caps
        inside_walls = [i for i in range(len(loops)) if i != main and points_inside(flat[i].mean(0)[None], [outline])[0]]
        rim_loops = [loops[i] for i in range(len(loops)) if i not in inside_walls]
        rim_flat = [flat[i] for i in range(len(loops)) if i not in inside_walls]
        new = [(f, 1) for f in _fill(bm, rim_loops + [inner], lambda c: points_inside(c, rim_flat + [outline]),
                                     height=lambda x, y: z)]
        for i in inside_walls:
            new += [(f, 1) for f in _fill(bm, [loops[i]], lambda c, i=i: points_inside(c, [flat[i]]), height=lambda x, y: z)]
        # walls in two courses: a bevel from the rim in to the wall's place, then straight to its end
        columns = [column(x, y) for x, y in outline]
        if lid:  # level the ceiling's edge: no column ends above its neighbours' middle height
            ends = np.array([end for _, end in columns])
            level = np.median([np.roll(ends, k) for k in (-2, -1, 0, 1, 2)], axis=0)
            columns = [(p, min(end, float(m))) for (p, end), m in zip(columns, level)]
        rings = [inner]
        for t in ((1.0,) if lean else (0.5, 1.0)):
            rings.append([bm.verts.new((float(p[0]), float(p[1]), float(z + t * (end - z)))) for p, end in columns])
        n = len(inner)
        for upper, lower in zip(rings, rings[1:]):
            for k in range(n):
                a, b, c, d = upper[k], upper[(k + 1) % n], lower[(k + 1) % n], lower[k]
                new += [(bm.faces.new((a, b, c)), 2), (bm.faces.new((a, c, d)), 2)]
        end = rings[-1]
        end2 = np.array([v.co[:2] for v in end])
        pts = []
        if lid and not lean:  # a ceiling that follows the lid: points inside it, each one wall under the surface
            step = 0.15 * size
            gx, gy = np.meshgrid(np.arange(end2[:, 0].min(), end2[:, 0].max(), step),
                                 np.arange(end2[:, 1].min(), end2[:, 1].max(), step))
            grid = np.c_[gx.ravel(), gy.ravel()]
            if len(grid):
                pts = grid[points_inside(grid, [end2]) & (distance_to(grid, [end2]) > 0.4 * step)]
        new += [(f, 3) for f in _fill(bm, [end], lambda c: points_inside(c, [end2]), pts=pts, height=far)]
        depth = float(abs(np.median([v.co.z for v in end]) - z))
    for f, kind in new:
        f[tag] = kind
        f[cap] = 1
    ring_pts = np.array([v.co[:] for v in loops[main]])
    if section_loops(bm, z):
        bm.free()
        raise NotHollow(RIM_OPEN)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(me)
    bm.free()
    me.update()
    return {"ring": ring_pts, "depth": depth}


def map_inside(ob, tile, inner, rim, lean=False, new_layer="vgac_inner"):  # pragma: no cover
    """Cut ob's new faces on the cell grid and give them their texture coordinates (cell_uv). Lean: nothing is cut,
    and the whole object spans one cell, so every face stays inside its square."""
    import bmesh
    me = ob.data
    bm = bmesh.new()
    bm.from_mesh(me)
    tag = bm.faces.layers.int.get(new_layer)
    uv = bm.loops.layers.uv.active
    if tag is None or uv is None:
        bm.free()
        return
    lo = np.array([min(v.co[i] for v in bm.verts) for i in range(3)])
    hi = np.array([max(v.co[i] for v in bm.verts) for i in range(3)])
    if lean:
        tile = float((hi - lo).max()) * 1.001
    for axis in range(3):
        if lean:
            break
        normal = [0.0, 0.0, 0.0]
        normal[axis] = 1.0
        for k in range(int(math.floor(lo[axis] / tile)) + 1, int(math.ceil(hi[axis] / tile))):
            faces = [f for f in bm.faces if f[tag]]
            geom = faces + list({e for f in faces for e in f.edges}) + list({v for f in faces for v in f.verts})
            co = [0.0, 0.0, 0.0]
            co[axis] = k * tile
            bmesh.ops.bisect_plane(bm, geom=geom, plane_co=co, plane_no=normal, dist=1e-6)
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])
    bm.normal_update()
    for f in bm.faces:
        kind = f[tag]
        if not kind:
            continue
        corners = np.array([v.co[:] for v in f.verts])
        coords = cell_uv(corners - lo if lean else corners, f.normal[:], tile, rim if kind == 1 else inner)
        f.smooth = kind == 3  # the floor and the ceiling shade as one surface; the rim and walls keep their corners
        for e in f.edges:
            if any(g[tag] != kind for g in e.link_faces):
                e.smooth = False
        for loop, c in zip(f.loops, coords):
            loop[uv].uv = (float(c[0]), float(c[1]))
    bm.to_mesh(me)
    bm.free()
    me.update()


def wall_samples(me, z, count=SAMPLES, seed=7):  # pragma: no cover
    """Texture points on the body's own outer walls under the seam, spread by area: where the inside takes its colours."""
    uvl = me.uv_layers.active
    if uvl is None:
        return []
    caps = [0] * len(me.polygons)
    if me.attributes.get("vgac_cap"):
        me.attributes["vgac_cap"].data.foreach_get("value", caps)
    faces = [p for p, c in zip(me.polygons, caps) if not c and p.center.z < z and abs(p.normal.z) < 0.5]
    if not faces:
        return []
    area = np.array([p.area for p in faces])
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(faces), size=count, p=area / area.sum())
    out = []
    for i in pick:
        corners = np.array([uvl.data[li].uv[:] for li in faces[i].loop_indices][:3])
        a, b = rng.random(2)
        if a + b > 1:
            a, b = 1 - a, 1 - b
        p = corners[0] + a * (corners[1] - corners[0]) + b * (corners[2] - corners[0])
        out.append([round(float(p[0]), 5), round(float(p[1]), 5)])
    return out
