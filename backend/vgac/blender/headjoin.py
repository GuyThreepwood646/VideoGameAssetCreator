"""Blender headless: one closed, smooth surface and one texture for a model joined from two builds (the head built on
its own, vgac/headgraft.py).

Run: blender -b --python headjoin.py -- <graft.glb> <out.glb> --maps maps.json [--tex 2048] [--padding 8] [--margin 16]
     [--strip N]

Input: the joined mesh with its UVs on a square sheet twice the texture size (the body's texture top-left, the head's
top-right), and the sheets (maps.json: {key: png}). headgraft cut the body and the head at two rings one triangle's
height apart, already matched in shape and skin tone, and closed the gap with a strip of triangles (the last N faces,
--strip), which read the body's texture (a four-view head's read its own throat skin). Here:
1. Vertices are welded into one closed surface; head faces nobody can see (the inner wall of a head built as a thin
   shell) are deleted with any loose bits they leave; what is still open, a small tear, is filled, and the result is
   repaired until it is one piece with no open or folded edge; the strip's vertices
   and their neighbours are smoothed a little so the two necks meet without a crease, and the whole model is shaded
   smooth.
2. Faces made here (fills) take texture positions their corners already have.
3. Every texture piece is packed again to fill one square texture (Blender's packer, no rotation, relative sizes kept,
   so the head keeps the share headgraft gave it and the normal map's directions stay valid).
4. Every map is copied texel by texel from the sheet through each triangle's old and new texture positions (the mesh
   does not change, so nothing is cast or baked: no ray picks up a collar's inside or a neighbouring surface), then
   grown past the pieces' edges.
One material, one atlas, the usual size.

Writes <out.glb>, the maps next to it (<key>.png) and <out>_report.json: closing, faces, copy seconds.
"""
import json
import os
import sys
import time

import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402
import rebake  # noqa: E402

argv = _common.after_double_dash()
src, dst = os.path.abspath(argv[0]), os.path.abspath(argv[1])
maps_json = _common.opt("--maps", None)
tex_size = int(_common.opt("--tex", 2048))
padding_px = int(_common.opt("--padding", max(4, tex_size // 256)))
strip_faces = int(_common.opt("--strip", 0))
# four-view head builds: the faces that fill holes take their texture texel by texel from the nearest point of the
# surface as it came in, where a Pixal3D head's outer skin has small holes that its inner wall hid
fill_nearest = _common.flag("--fill-nearest")
# ... and where a filled or bridging face touches the head (or the strip, which the graft put on the head's half of
# the sheet, or on an open neck on the body's half), from the nearest point of the head's side only: next to it the
# body's surface is a collar's dark inside
skin_fill = fill_nearest and _common.flag("--skin-fill")
SMOOTH_FACTOR = 0.5
SMOOTH_STEPS = 3
REPAIR_ROUNDS = 4
NEAR_UV = 0.02  # of the sheet: a filled face whose corners' texture positions are this close keeps them
margin_px = int(_common.opt("--margin", max(8, tex_size // 128)))
with open(maps_json) as f:
    maps = {k: v for k, v in json.load(f).items() if v and os.path.isfile(v)}

t0 = time.time()
_common.open_glb(src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
if not meshes:
    raise SystemExit("no mesh")
mesh = meshes[0]
bpy.ops.object.select_all(action="DESELECT")
mesh.select_set(True)
bpy.context.view_layer.objects.active = mesh


def _boundary_loops(bm):
    """Open edges grouped into connected loops, largest first: [(edges, verts)]."""
    open_e = [e for e in bm.edges if e.is_boundary]
    seen, loops = set(), []
    for e0 in open_e:
        if e0.index in seen:
            continue
        stack, edges, verts = [e0], [], set()
        seen.add(e0.index)
        while stack:
            e = stack.pop()
            edges.append(e)
            for v in e.verts:
                verts.add(v)
                for e2 in v.link_edges:
                    if e2.is_boundary and e2.index not in seen:
                        seen.add(e2.index)
                        stack.append(e2)
        loops.append((edges, verts))
    loops.sort(key=lambda lv: -len(lv[0]))
    return loops


def _body_face(f, old, uv):
    """The body's triangle (texture on the left half of the sheet) a new face rests on: one sharing an edge with it,
    else one sharing a corner; None when it touches no body surface."""
    best = None
    for e in f.edges:
        for g in e.link_faces:
            if g is not f and g in old and g.is_valid and all(l[uv].uv.x < 0.5 for l in g.loops):
                return g
    for v in f.verts:
        for g in v.link_faces:
            if g in old and g.is_valid and all(l[uv].uv.x < 0.5 for l in g.loops):
                best = best or g
    return best


def _uv_on(g, uv, p):
    """The texture position of point p under the triangle g's own mapping."""
    a, b, c = (l.vert.co for l in g.loops[:3])
    ua, ub, uc = (l[uv].uv for l in g.loops[:3])
    v0, v1, v2 = b - a, c - a, p - a
    d00, d01, d11 = v0.dot(v0), v0.dot(v1), v1.dot(v1)
    d20, d21 = v2.dot(v0), v2.dot(v1)
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-20:
        return ua.copy()
    s_ = (d11 * d20 - d01 * d21) / den
    t_ = (d00 * d21 - d01 * d20) / den
    # held inside the triangle (past its edge the texture can be another piece or padding): the strip repeats the
    # colour along the body's edge, one triangle's height
    w = [max(0.0, 1.0 - s_ - t_), max(0.0, s_), max(0.0, t_)]
    n = sum(w) or 1.0
    return (ua * w[0] + ub * w[1] + uc * w[2]) / n


def drop_hidden(bm, uv, keep=()):
    """The head's faces nobody can see, deleted: a head build can come out as a thin shell whose inner wall lines
    the head and neck. headgraft keeps only the outer skin at the ring, so the inner wall would be left with an open
    edge over the ring for the filling below to cap. A head face (texture on the right half of the sheet) is hidden
    when the rays from just in front of it, along its normal and along each of the six axes, all hit the model.
    With skin_fill only faces turned in toward the head's middle are inner wall (skin under hair faces out and is
    kept: without it the hair's lower edge was closed by a flat cap that stood out at the nape), and `keep` (the
    graft's strip) is never deleted. Returns how many were deleted."""
    import bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    bm.faces.ensure_lookup_table()
    tree = BVHTree.FromBMesh(bm)
    lo = Vector((min(v.co.x for v in bm.verts), min(v.co.y for v in bm.verts), min(v.co.z for v in bm.verts)))
    hi = Vector((max(v.co.x for v in bm.verts), max(v.co.y for v in bm.verts), max(v.co.z for v in bm.verts)))
    eps = 1e-4 * (hi - lo).length
    axes = [Vector(d) for d in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))]
    hidden = []
    keep = set(keep)
    mid = None
    if skin_fill:
        head = [f.calc_center_median() for f in bm.faces if all(l[uv].uv.x > 0.5 for l in f.loops)]
        if head:
            mid = sum(head, Vector()) / len(head)
    for f in bm.faces:
        if f.normal.length < 0.5 or f in keep or not all(l[uv].uv.x > 0.5 for l in f.loops):
            continue
        if mid is not None:
            out = f.calc_center_median() - mid
            if f.normal.x * out.x + f.normal.z * out.z > 0:
                continue
        c = f.calc_center_median() + f.normal * eps
        if all(tree.ray_cast(c, d)[0] is not None for d in (f.normal, *axes)):
            hidden.append(f)
    if hidden:
        bmesh.ops.delete(bm, geom=hidden, context="FACES_ONLY")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
    return len(hidden)


def _pieces(bm):
    """The faces in connected pieces (across shared edges), largest first."""
    seen, out = set(), []
    for f in bm.faces:
        if f in seen:
            continue
        comp, stack = [f], [f]
        seen.add(f)
        while stack:
            g = stack.pop()
            for e in g.edges:
                for h in e.link_faces:
                    if h not in seen:
                        seen.add(h)
                        comp.append(h)
                        stack.append(h)
        out.append(comp)
    out.sort(key=len, reverse=True)
    return out


def keep_largest(bm):
    """All but the largest piece deleted (bits of skin left between deleted hidden faces). Returns faces deleted."""
    import bmesh
    extra = [f for comp in _pieces(bm)[1:] for f in comp]
    if extra:
        bmesh.ops.delete(bm, geom=extra, context="FACES_ONLY")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERTS")
    return len(extra)


def fill_open(bm, rep):
    """Every open loop filled: Blender's hole fill, else a fan from a new middle point."""
    import bmesh
    bm.edges.ensure_lookup_table()
    bm.edges.index_update()
    for edges, _ in _boundary_loops(bm):
        try:
            bmesh.ops.holes_fill(bm, edges=edges, sides=0)
        except Exception as ex:
            rep.setdefault("fill_errors", []).append(str(ex)[:80])
    for edges, verts in _boundary_loops(bm):
        # what holes_fill leaves (a hole whose edge touches itself): a fan from a new middle point
        if len(edges) > 200:
            continue
        try:
            c = sum((v.co for v in verts), verts.__iter__().__next__().co * 0) / len(verts)
            mid = bm.verts.new(c)
            for e in edges:
                a_, b_ = e.verts
                try:
                    bm.faces.new((a_, b_, mid))
                except ValueError:
                    pass
        except Exception as ex:
            rep.setdefault("fill_errors", []).append(str(ex)[:80])
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 3])


def repair(bm, old, rep):
    """One closed surface in one piece: an edge with more than two faces loses the faces made here on it (else its
    smallest, after the first round every face on it), a face repeated with the same corners goes, the hole that
    leaves is filled again, and loose pieces are dropped; up to REPAIR_ROUNDS times."""
    import bmesh
    for n in range(REPAIR_ROUNDS):
        bm.verts.index_update()
        bad = [e for e in bm.edges if len(e.link_faces) > 2]
        if not bad and not any(e.is_boundary for e in bm.edges) and len(_pieces(bm)) == 1:
            break
        drop = set()
        for e in bad:
            # first the faces made here on it (else its smallest); if that did not settle it, every face on it
            made = [f for f in e.link_faces if f not in old]
            drop |= set(e.link_faces) if n else set(made or [min(e.link_faces, key=lambda f: f.calc_area())])
        corners: dict = {}
        for f in bm.faces:  # a face twice over (the same corners) folds the surface onto itself
            k = frozenset(v.index for v in f.verts)
            if k in corners:
                drop.add(f)
            corners[k] = f
        if drop:
            bmesh.ops.delete(bm, geom=list(drop), context="FACES_ONLY")
        keep_largest(bm)
        fill_open(bm, rep)
        rep["repair_rounds"] = n + 1


FILL_ATTR = "vgac_fill"
SOURCE = {}


def _remember_source(bm, uv):
    """The surface as it came in (inner walls and all), for fill_nearest: a tree to find the nearest point on it, and
    each triangle's corners and texture positions."""
    from mathutils.bvhtree import BVHTree
    bm.faces.ensure_lookup_table()
    tris = [f for f in bm.faces if len(f.verts) == 3]
    SOURCE["co"] = np.array([[tuple(v.co) for v in f.verts] for f in tris], dtype=np.float64)
    SOURCE["uv"] = np.array([[tuple(l[uv].uv) for l in f.loops] for f in tris], dtype=np.float64)
    SOURCE["tree"] = BVHTree.FromPolygons([tuple(p) for p in SOURCE["co"].reshape(-1, 3)],
                                          [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(tris))])
    if skin_fill:
        head = np.flatnonzero(SOURCE["uv"][:, :, 0].mean(axis=1) >= 0.5)
        SOURCE["head"] = head
        SOURCE["head_tree"] = BVHTree.FromPolygons([tuple(p) for p in SOURCE["co"][head].reshape(-1, 3)],
                                                   [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(head))])


def _nearest_uv(points, head_only=None):
    """Texture positions (on the incoming sheet) of the nearest points of the incoming surface to `points` (where
    head_only is set, of the head's side of it)."""
    from mathutils import Vector
    tree, co, tuv = SOURCE["tree"], SOURCE["co"], SOURCE["uv"]
    idx = np.empty(len(points), dtype=np.int64)
    loc = np.empty((len(points), 3))
    for i, p in enumerate(points):
        if head_only is not None and head_only[i] and len(SOURCE.get("head", ())):
            hit = SOURCE["head_tree"].find_nearest(Vector(p))
            if hit[2] is not None:
                idx[i] = SOURCE["head"][hit[2]]
                loc[i] = tuple(hit[0])
                continue
        hit = tree.find_nearest(Vector(p))
        idx[i] = hit[2] if hit[2] is not None else 0
        loc[i] = tuple(hit[0]) if hit[0] is not None else p
    a, b, c = co[idx, 0], co[idx, 1], co[idx, 2]
    v0, v1, v2 = b - a, c - a, loc - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    den = np.where(np.abs(d00 * d11 - d01 * d01) < 1e-20, 1.0, d00 * d11 - d01 * d01)
    s_ = np.clip((d11 * d20 - d01 * d21) / den, 0, 1)
    t_ = np.clip((d00 * d21 - d01 * d20) / den, 0, 1)
    w0 = np.clip(1 - s_ - t_, 0, None)
    n = (w0 + s_ + t_)[:, None]
    w = np.stack([w0, s_, t_], axis=1) / np.where(n == 0, 1, n)
    return (w[:, :, None] * tuv[idx]).sum(axis=1)


def _own_pieces(fills, old, uv):
    """Each filled face given its own texture piece, laid flat at the texture density of the faces as they came in
    (a fill's corners share one position, or lie on different pieces: no texels of its own), so the copy can give its
    texels the colours of the nearest incoming surface. Returns how many."""
    num = den = 0.0
    for f in old:
        if f.is_valid and len(f.loops) == 3:
            a, b, c = (l[uv].uv for l in f.loops)
            num += abs((b - a).cross(c - a)) / 2
            den += f.calc_area()
    k = (num / den) ** 0.5 if den > 0 and num > 0 else 1.0
    for f in fills:
        a, b, c = (l.vert.co for l in f.loops[:3])
        # from the corners: a face made by the fills has no normal yet
        e1 = (b - a).normalized()
        e2 = (b - a).cross(c - a).cross(e1).normalized()
        for l in f.loops:
            d = l.vert.co - a
            l[uv].uv = (0.5 + d.dot(e1) * k, 0.5 + d.dot(e2) * k)
    return len(fills)


def close_shell(obj):
    """One closed surface: the body's ring and the head's ring are bridged, and small tears are filled. All faces are
    triangles on return and the new ones are selected. Returns a report."""
    import bmesh
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    if fill_nearest:
        bm.faces.layers.int.new(FILL_ATTR)  # made first: a new layer invalidates the faces already held
    bm.faces.ensure_lookup_table()
    bridge_faces = list(bm.faces[len(bm.faces) - strip_faces:]) if 0 < strip_faces <= len(bm.faces) else None
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)  # glTF splits vertices at texture seams
    uv = bm.loops.layers.uv.active
    bm.normal_update()
    if fill_nearest:
        _remember_source(bm, uv)
    hidden = drop_hidden(bm, uv, bridge_faces or ())
    loose_faces = keep_largest(bm)
    bm.edges.ensure_lookup_table()
    before = sum(1 for e in bm.edges if e.is_boundary)
    for f in bm.faces:
        f.select = False
    old = set(bm.faces)
    loops = _boundary_loops(bm)

    def is_head(edges):
        # the graft put the head's texture on the right half of the sheet (u above 0.5), the body's on the left
        us = [l[uv].uv.x for e in edges for f in e.link_faces for l in f.loops]
        return bool(us) and sum(us) / len(us) > 0.5

    heads = [l for l in loops if is_head(l[0])]
    bodies = [l for l in loops if not is_head(l[0])]
    rep = {"hidden_faces_dropped": hidden, "loose_faces_dropped": loose_faces, "open_edges_before": before, "head_loops": [len(l[0]) for l in heads][:8],
           "body_loops": [len(l[0]) for l in bodies][:8], "bridged": False}
    # (with skin_fill the graft's strip already joins the rings: what is left open on each side is a hole in that
    # side's skin, and bridging a head hole to a body hole stood a flap out at the nape)
    if heads and bodies and not skin_fill:
        try:
            res = bmesh.ops.bridge_loops(bm, edges=heads[0][0] + bodies[0][0], use_pairs=False, twist_offset=0)
            rep["bridged"] = bool(res.get("faces"))
        except Exception as ex:  # a loop that touches itself cannot be bridged
            rep["bridge_error"] = str(ex)
    fill_open(bm, rep)
    repair(bm, old, rep)
    if strip_faces and bridge_faces is not None:
        # the strip and the ring of vertices round it, smoothed a little: the two necks meet at slightly different
        # slopes, a crease a grazing light shows
        band = {v for f in bridge_faces if f.is_valid for v in f.verts}
        band |= {e.other_vert(v) for v in list(band) for e in v.link_edges}
        for _ in range(SMOOTH_STEPS):
            bmesh.ops.smooth_vert(bm, verts=list(band), factor=SMOOTH_FACTOR, use_axis_x=True, use_axis_y=True,
                                  use_axis_z=True)
        rep["smoothed_vertices"] = len(band)
    new = [f for f in bm.faces if f not in old]
    # the new faces read the body's texture: each strip face takes the texture mapping of the body triangle at the
    # ring it rests on, so the strip shows the body's neck along the ring and runs on from it without a break. A face
    # with no body triangle under it (a filled hole) keeps its corners' own positions when they lie close together (one
    # texture piece), else takes one corner's position for all (spread over the sheet it would read everything between).
    # Either way it shares positions with its piece and is packed with it.
    at = {}
    for f in old:
        if f.is_valid:
            for l in f.loops:
                at.setdefault(l.vert, l[uv].uv.copy())
    mapped = 0
    fill_layer = bm.faces.layers.int.get(FILL_ATTR) if fill_nearest else None
    head_verts = {v for f in old if f.is_valid and sum(l[uv].uv.x for l in f.loops) / len(f.loops) >= 0.5
                  for v in f.verts} if skin_fill else set()
    skin_faces = 0
    for f in new:
        f.select = True
        if skin_fill and any(v in head_verts for v in f.verts):
            f[fill_layer] = 2  # its texels from the nearest point of the head's side (laid out by _own_pieces)
            skin_faces += 1
            continue
        base = _body_face(f, old, uv)
        if base is not None:
            for l in f.loops:
                l[uv].uv = _uv_on(base, uv, l.vert.co)
            mapped += 1
            continue
        if fill_nearest:
            f[fill_layer] = 1  # a filled hole: its texels are read from the nearest incoming surface in the copy
        corners = [at[v] for v in f.verts if v in at]
        if not corners:
            continue
        if len(corners) == len(f.verts) and max((a - b).length for a in corners for b in corners) < NEAR_UV:
            for l in f.loops:  # corners on one texture piece: each its own position
                l[uv].uv = at[l.vert]
            continue
        body_side = [c for c in corners if c.x < 0.5]
        pick = (body_side or corners)[0]
        for l in f.loops:
            l[uv].uv = pick
    rep["strip_faces_mapped"] = mapped
    if skin_fill:
        rep["skin_fill_faces"] = skin_faces
    if fill_nearest:
        rep["fill_pieces"] = _own_pieces([f for f in new if f.is_valid and f[fill_layer]], old, uv)
    for f in bm.faces:
        f.smooth = True
    rep["new_faces"] = len(new)
    rep["open_edges_after"] = sum(1 for e in bm.edges if e.is_boundary)
    rep["non_manifold_edges_after"] = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    rep["pieces_after"] = len(_pieces(bm))
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    return rep


def _uvs(me):
    a = np.empty(len(me.loops) * 2, dtype=np.float32)
    me.uv_layers.active.data.foreach_get("uv", a)
    return a.reshape(-1, 2).astype(np.float64)


def _tris(me):
    n = len(me.polygons)
    start = np.empty(n, dtype=np.int64)
    total = np.empty(n, dtype=np.int64)
    me.polygons.foreach_get("loop_start", start)
    me.polygons.foreach_get("loop_total", total)
    if (total != 3).any():
        raise SystemExit("not all triangles")
    return start[:, None] + np.arange(3)[None, :]


def raster(dst_uv, src_uv, tris, size):
    """Every texel of the new layout that a triangle covers: (row, column, source u, source v, triangle, its three
    weights), rows from
    the bottom (Blender's image order), in triangle order so a texel two triangles share takes the later one's value.
    A texel whose centre is within a small margin of a triangle counts, so neighbouring triangles leave no gaps. The
    triangles are tested in batches of like-sized boxes (a loop over 50 000 triangles took minutes per size)."""
    P = dst_uv * size - 0.5
    X, Y = P[tris, 0], P[tris, 1]
    x0 = np.maximum(0, np.floor(X.min(axis=1))).astype(np.int64)
    x1 = np.minimum(size - 1, np.ceil(X.max(axis=1))).astype(np.int64)
    y0 = np.maximum(0, np.floor(Y.min(axis=1))).astype(np.int64)
    y1 = np.minimum(size - 1, np.ceil(Y.max(axis=1))).astype(np.int64)
    d = (Y[:, 1] - Y[:, 2]) * (X[:, 0] - X[:, 2]) + (X[:, 2] - X[:, 1]) * (Y[:, 0] - Y[:, 2])
    ok = (x1 >= x0) & (y1 >= y0) & (np.abs(d) >= 1e-12)
    span = np.maximum(x1 - x0, y1 - y0) + 1
    S = src_uv[tris]
    rows, cols, su, sv, tri_of, bary = [], [], [], [], [], []
    k = 4
    done = np.zeros(len(tris), dtype=bool)
    while not done[ok].all():
        group = np.where(ok & ~done & (span <= k))[0]
        done[group] = True
        step = max(1, int(4_000_000 // (k * k)))
        for a in range(0, len(group), step):
            t = group[a:a + step]
            gx = x0[t, None, None] + np.arange(k)[None, None, :]
            gy = y0[t, None, None] + np.arange(k)[None, :, None]
            box = (gx <= x1[t, None, None]) & (gy <= y1[t, None, None])
            xs, ys, dd = X[t][:, :, None, None], Y[t][:, :, None, None], d[t, None, None]
            l0 = ((ys[:, 1] - ys[:, 2]) * (gx - xs[:, 2]) + (xs[:, 2] - xs[:, 1]) * (gy - ys[:, 2])) / dd
            l1 = ((ys[:, 2] - ys[:, 0]) * (gx - xs[:, 2]) + (xs[:, 0] - xs[:, 2]) * (gy - ys[:, 2])) / dd
            l2 = 1.0 - l0 - l1
            m = box & (l0 >= -0.05) & (l1 >= -0.05) & (l2 >= -0.05)
            if not m.any():
                continue
            ti, yi, xi = np.nonzero(m)
            b = np.stack([l0[m], l1[m], l2[m]], axis=1)
            b = np.clip(b, 0.0, None)
            b /= b.sum(axis=1, keepdims=True)
            s = S[t[ti]]
            rows.append(gy[ti, yi, 0])
            cols.append(gx[ti, 0, xi])
            su.append((b * s[:, :, 0]).sum(axis=1))
            sv.append((b * s[:, :, 1]).sum(axis=1))
            tri_of.append(t[ti])
            bary.append(b)
        k *= 2
    if not rows:
        e = np.zeros(0, dtype=np.int64)
        return e, e, np.zeros(0), np.zeros(0), e, np.zeros((0, 3))
    cat = np.concatenate
    tri_of = cat(tri_of)
    order = np.argsort(tri_of, kind="stable")
    return cat(rows)[order], cat(cols)[order], cat(su)[order], cat(sv)[order], tri_of[order], cat(bary)[order]


def _read(path):
    img = bpy.data.images.load(path, check_existing=False)
    img.colorspace_settings.name = "Non-Color"  # raw values: copied as stored
    w, h = img.size[:]
    a = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(a)
    bpy.data.images.remove(img)
    return a.reshape(h, w, 4)


def _sample(img, u, v):
    """Bilinear reads of img (rows from the bottom) at texture positions u, v."""
    h, w = img.shape[:2]
    x = np.clip(u * w - 0.5, 0, w - 1)
    y = np.clip(v * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, w - 1), np.minimum(y0 + 1, h - 1)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    top = img[y0, x0] * (1 - fx) + img[y0, x1] * fx
    bot = img[y1, x0] * (1 - fx) + img[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _grow(img, filled, steps):
    """Texels outside the pieces take the mean of their filled neighbours (the eight round them, wrapping at the
    edges), `steps` texels out; the rest takes the map's mean (so smaller mip levels do not darken toward the edges).
    Only the new texels of each step are averaged (shifting whole 4096-texel maps eight times a step took minutes)."""
    img = img.copy()
    filled = filled.copy()
    h, w = filled.shape
    offs = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))
    for _ in range(steps):
        cnt = np.zeros(filled.shape, dtype=np.float32)
        for dy, dx in offs:
            cnt += np.roll(np.roll(filled, dy, axis=0), dx, axis=1)
        new = ~filled & (cnt > 0)
        if not new.any():
            break
        ys, xs = np.nonzero(new)
        acc = np.zeros((len(ys), img.shape[2]), dtype=img.dtype)
        for dy, dx in offs:
            ny, nx = (ys - dy) % h, (xs - dx) % w
            acc += img[ny, nx] * filled[ny, nx][:, None]
        img[ys, xs] = acc / cnt[ys, xs][:, None]
        filled[ys, xs] = True
    if filled.any():
        img[~filled] = img[filled].mean(axis=0)
    return img


def _write(arr, path):
    h, w = arr.shape[:2]
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "Non-Color"
    out = arr.copy()
    out[..., 3] = 1.0
    img.pixels.foreach_set(out.reshape(-1).astype(np.float32))
    img.filepath_raw = path
    img.file_format = "PNG"
    img.save()
    return img


closing = close_shell(mesh)
print("HEADJOIN close", json.dumps(closing))
me = mesh.data
tris = _tris(me)
src_uv = _uvs(me)
sel = np.zeros(len(me.polygons), dtype=bool)
me.polygons.foreach_get("select", sel)
margin = max(1.0, padding_px / 2.0) / float(max(1, tex_size))
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.uv.select_all(action="SELECT")
try:
    bpy.ops.uv.pack_islands(rotate=False, scale=True, margin_method="FRACTION", margin=margin, shape_method="CONCAVE")
except (TypeError, RuntimeError) as e:
    print("HEADJOIN concave packing unavailable:", e)
    bpy.ops.uv.pack_islands(rotate=False, scale=True, margin=margin)
bpy.ops.object.mode_set(mode="OBJECT")
if mesh.data.has_custom_normals:
    bpy.ops.mesh.customdata_custom_splitnormals_clear()
dst_uv = _uvs(me)

t1 = time.time()
out_dir = os.path.dirname(dst)
written, images, sizes = {}, {}, {}
cache = {}
fill_texels = {}
fill_without = {}
fills = np.zeros(len(me.polygons), dtype=bool)
skin_fills = fills
if fill_nearest and FILL_ATTR in me.attributes:
    fv = np.zeros(len(me.polygons), dtype=np.int32)
    me.attributes[FILL_ATTR].data.foreach_get("value", fv)
    fills = fv > 0
    skin_fills = fv == 2
    me.attributes.remove(me.attributes[FILL_ATTR])
loop_vert = np.empty(len(me.loops), dtype=np.int64)
me.loops.foreach_get("vertex_index", loop_vert)
vco = np.empty(len(me.vertices) * 3, dtype=np.float64)
me.vertices.foreach_get("co", vco)
vco = vco.reshape(-1, 3)
for key in ("base_color", "metallic", "roughness", "ao", "normal"):
    if key not in maps:
        continue
    sheet = _read(maps[key])
    # AO keeps its own resolution (half the sheet, as the body's AO is half the texture size)
    size = int(tex_size) if key != "ao" else max(64, min(int(tex_size), sheet.shape[0] // 2))
    if size not in cache:
        r = list(raster(dst_uv, src_uv, tris, size))
        if fill_nearest and fills.any():
            m = fills[r[4]]
            corners = vco[loop_vert[tris[r[4][m]]]]  # (n, 3 corners, xyz)
            points = (r[5][m][:, :, None] * corners).sum(axis=1)
            nuv = _nearest_uv(points, skin_fills[r[4][m]] if skin_fill else None)
            r[2][m], r[3][m] = nuv[:, 0], nuv[:, 1]
            fill_texels[size] = int(m.sum())
        cache[size] = r
    rows, cols, su, sv, tri_of, _ = cache[size]
    if fill_nearest and size not in fill_without:
        fill_without[size] = int((fills & ~np.isin(np.arange(len(fills)), tri_of)).sum())
    vals = _sample(sheet, su, sv)
    if key == "normal":
        vals[sel[tri_of]] = (0.5, 0.5, 1.0, 1.0)  # the bridge: no detail of its own
    out = np.zeros((size, size, 4), dtype=np.float32)
    filled = np.zeros((size, size), dtype=bool)
    out[rows, cols] = vals
    filled[rows, cols] = True
    out = _grow(out, filled, max(2, int(margin_px)))
    path = os.path.join(out_dir, f"{key}.png")
    images[key] = _write(out, path)
    images[key].colorspace_settings.name = rebake.MAPS[key][0]
    written[key] = path
    sizes[key] = size
    del sheet
copy_seconds = round(time.time() - t1, 2)
me.materials.clear()
me.materials.append(rebake._final_material(images))
bpy.ops.object.select_all(action="DESELECT")
mesh.select_set(True)
bpy.context.view_layer.objects.active = mesh
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True, export_apply=True)
report = {"faces": len(mesh.data.polygons), "tex": tex_size, "padding_px": padding_px, "margin_px": margin_px,
          "copy": {"maps": written, "sizes": sizes, "seconds": copy_seconds, "fill_faces": int(fills.sum()),
                   "fill_texels": fill_texels, "fill_faces_without_texels": fill_without}, "closing": closing,
          "seconds": round(time.time() - t0, 1)}
with open(os.path.splitext(dst)[0] + "_report.json", "w") as f:
    json.dump(report, f, indent=1, default=str)
print("HEADJOIN done", json.dumps({k: report[k] for k in ("faces", "seconds")}))
