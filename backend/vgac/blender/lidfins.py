"""Blender headless: replace the surface standing out round each eye of a character's head with a smooth lid patch.

Run: blender -b --python lidfins.py -- <in.glb> <out.glb> --job <json> --report <json>

The job (vgac/lidfins.py) is in the head camera's frame: u right, v up, w away from the camera, metres from the target.
For each eye the faces whose middle lies inside the ellipse (and not far in front of or behind the lid) are deleted, a
loose piece hanging from above (a lock of hair) excepted. The hole is filled with an even mesh whose depth follows a
smooth surface fitted to the rim, the rim itself kept where it is. The new faces take their UVs from the square of
texture the job names, mapped straight from the front. The model is written only when it has no more open edges.
"""
import json
import math
import os
import sys

WELD_M = 0.00005
REACH_M = 0.05  # faces welded and judged within this far of an eye
NEAR_W_M = 0.045  # faces this far in front of the lid, or behind it, are never touched
BEHIND_W_M = 0.015
STANDING_M = 0.002  # surface this far in front of the fitted lid stands out
LOCK_M = 0.008  # and a lock of hair stands this far out
OPEN_U, OPEN_V = 0.58, 0.9  # the eye opening a lock is eased out of, in shares of the ellipse
LOCK_UP = 1.5  # a standing piece reaching this many ellipse heights above the eye is a lock of hair, left alone
SPACING_MIN_M, SPACING_MAX_M = 0.0022, 0.005


def fit_quadric(points):
    """Coefficients of w = c0 + c1 u + c2 v + c3 u^2 + c4 uv + c5 v^2 through the (u, v, w) points (least squares)."""
    n = 6
    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for u, v, w in points:
        row = (1.0, u * 100, v * 100, u * u * 1e4, u * v * 1e4, v * v * 1e4)
        for i in range(n):
            b[i] += row[i] * w
            for j in range(n):
                a[i][j] += row[i] * row[j]
    for i in range(n):
        a[i][i] += 1e-9
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(a[r][c]))
        a[c], a[p], b[c], b[p] = a[p], a[c], b[p], b[c]
        for r in range(c + 1, n):
            f = a[r][c] / a[c][c]
            b[r] -= f * b[c]
            for j in range(c, n):
                a[r][j] -= f * a[c][j]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - sum(a[i][j] * x[j] for j in range(i + 1, n))) / a[i][i]
    return x


def quadric(c, u, v):
    u, v = u * 100, v * 100
    return c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v


def inside(poly, u, v):
    hit = False
    for i in range(len(poly)):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % len(poly)]
        if (y1 > v) != (y2 > v) and u < (x2 - x1) * (v - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def segment_distance(poly, u, v):
    best = float("inf")
    for i in range(len(poly)):
        (ax, ay), (bx, by) = poly[i], poly[(i + 1) % len(poly)]
        dx, dy = bx - ax, by - ay
        t = max(0.0, min(1.0, ((u - ax) * dx + (v - ay) * dy) / max(dx * dx + dy * dy, 1e-18)))
        best = min(best, math.hypot(u - ax - dx * t, v - ay - dy * t))
    return best


def close_hole(gone, around, locks):
    """Grow the set of faces to delete until its hole is one even piece: no corner where the rim touches itself, and no
    scrap of surface left floating inside."""
    while True:
        more = set()
        rim = {}
        for f in gone:
            for e in f.edges:
                if any(g not in gone for g in e.link_faces):
                    for v in e.verts:
                        rim[v] = rim.get(v, 0) + 1
        for e in {e for v in rim for e in v.link_edges}:  # an edge across the hole the fill would use a third time
            a, b = e.verts
            if a in rim and b in rim and e.link_faces and not any(g in gone for g in e.link_faces):
                more.update(g for g in e.link_faces if g not in locks)
        left, seen = around - gone, set()
        for f in left:
            if f in seen:
                continue
            piece, todo, outside = [], [f], False
            seen.add(f)
            while todo:
                g = todo.pop()
                piece.append(g)
                for e in g.edges:
                    for h in e.link_faces:
                        if h in gone or h in seen:
                            continue
                        if h not in around:
                            outside = True
                            continue
                        seen.add(h)
                        todo.append(h)
            if not outside and not locks.intersection(piece):
                more.update(piece)
        if not more - gone:
            return
        gone |= more


def eased(d, flat, gone):
    """1 up to `flat`, easing to 0 at `gone`."""
    t = min(max((gone - d) / (gone - flat), 0.0), 1.0)
    return t * t * (3 - 2 * t)


def loops_of(edges):
    """The simple closed vertex loops of the boundary edges (bmesh edges). A rim that touches itself at a corner is
    split there, so each loop passes a vertex once."""
    used, out = set(), []
    for first in edges:
        if first in used:
            continue
        loop, chain = first.link_loops[0], []
        while loop.edge not in used:
            used.add(loop.edge)
            chain.append(loop.vert)
            step = loop.link_loop_next
            while not step.edge.is_boundary:
                step = step.link_loop_radial_next.link_loop_next
            loop = step
        path = []
        for v in chain:
            if v in path:
                i = path.index(v)
                out.append(path[i:])
                del path[i + 1:]
            else:
                path.append(v)
        out.append(path)
    return [ring for ring in out if len(ring) > 2]


def main():  # pragma: no cover - runs inside Blender
    import bmesh
    import bpy
    from mathutils import Vector
    from mathutils.geometry import delaunay_2d_cdt

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _common  # noqa: E402

    argv = _common.after_double_dash()
    src_path, dst = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    job = json.load(open(_common.opt("--job", None), encoding="utf-8"))
    report_path = _common.opt("--report", None)
    _common.open_glb(src_path)
    body = max((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: len(o.data.polygons))
    MW = body.matrix_world.copy()
    MI = MW.inverted()

    def blender_axes(v):  # glTF (y up) -> Blender (z up)
        return Vector((v[0], -v[2], v[1]))

    cam = job["camera"]
    T, R, U, F = (blender_axes(cam[k]) for k in ("target", "right", "up", "forward"))

    def uvw(co):
        d = MW @ co - T
        return d.dot(R), d.dot(U), d.dot(F)

    def local(u, v, w):
        return MI @ (T + R * u + U * v + F * w)

    old = body.data
    shading = [c.vector.copy() for c in old.corner_normals]
    bm = bmesh.new()
    bm.from_mesh(old)
    kept_n = bm.loops.layers.float_vector.new("vgac_normal")  # the shading as it was, carried on each corner
    n = 0
    for f in bm.faces:
        for loop in f.loops:
            loop[kept_n] = shading[n]
            n += 1
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    near = [v for v in bm.verts if any((MW @ v.co - (T + R * e["centre"][0] + U * e["centre"][1] + F * e["lid"])).length
                                       < REACH_M for e in job["eyes"])]
    bmesh.ops.remove_doubles(bm, verts=near, dist=WELD_M)

    def counts():
        copy = bm.copy()
        bmesh.ops.remove_doubles(copy, verts=copy.verts[:], dist=WELD_M)
        out = (sum(1 for e in copy.edges if e.is_boundary), sum(1 for e in copy.edges if len(e.link_faces) > 2), len(copy.faces))
        copy.free()
        return out

    def ease_aside(verts, cu, cv, open_u, open_v):
        """Move a lock of hair sideways until it clears the eye opening, as one piece (its width is kept): all of the
        lock at the eye's height by the same amount, easing to nothing above and below."""
        if not verts:
            return
        at = [(v, uvw(v.co)) for v in verts]
        side = 1.0 if sum(p[0] for _v, p in at) > cu * len(at) else -1.0
        shift = 0.0
        for _v, (u, v, _w) in at:
            tall = (v - cv) / open_v
            if abs(tall) < 1.0:
                shift = max(shift, open_u * math.sqrt(1.0 - tall * tall) - (u - cu) * side)
        for vert, (u, v, w) in at:
            vert.co = local(u + side * shift * eased(abs(v - cv), open_v, 3 * open_v), v, w)

    def fill(ring, coef):
        """An even triangle mesh over one hole, as vertex triples facing the camera; None when the rim crosses itself in
        the front view."""
        poly = [uvw(v.co)[:2] for v in ring]
        edges = [math.dist(poly[i], poly[(i + 1) % len(poly)]) for i in range(len(poly))]
        spacing = min(max(sorted(edges)[len(edges) // 2], SPACING_MIN_M), SPACING_MAX_M)
        inner = []
        lo_u, hi_u = min(p[0] for p in poly), max(p[0] for p in poly)
        lo_v, hi_v = min(p[1] for p in poly), max(p[1] for p in poly)
        row, v = 0, lo_v
        while v <= hi_v:
            u = lo_u + (spacing / 2 if row % 2 else 0)
            while u <= hi_u:
                if inside(poly, u, v) and segment_distance(poly, u, v) > 0.6 * spacing:
                    inner.append((u, v))
                u += spacing
            v += spacing * 0.866
            row += 1
        pts = [Vector(p) for p in poly] + [Vector(p) for p in inner]
        area = sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1]
                   for i in range(len(poly)))
        order = list(range(len(poly))) if area > 0 else list(range(len(poly) - 1, -1, -1))
        pts2, _e, tris, orig, *_rest = delaunay_2d_cdt(pts, [], [order], 1, 1e-9)
        if not tris or any(not o for o in orig):
            return None
        verts = [ring[o[0]] if o[0] < len(poly) else None for o in orig]
        pos = [(p[0], p[1]) for p in pts2]
        rest = [uvw(v.co)[2] - quadric(coef, *pos[i]) if v is not None else 0.0 for i, v in enumerate(verts)]
        near_of = [set() for _ in verts]
        for t in tris:
            for a in t:
                near_of[a].update(b for b in t if b != a)
        free = [i for i, v in enumerate(verts) if v is None]
        for _ in range(300):
            for i in free:
                if near_of[i]:
                    rest[i] = sum(rest[j] for j in near_of[i]) / len(near_of[i])
        for i in free:
            verts[i] = bm.verts.new(local(pos[i][0], pos[i][1], quadric(coef, *pos[i]) + rest[i]))
        out = []
        for t in tris:
            vs = [verts[i] for i in t]
            a, b, c = (uvw(x.co)[:2] for x in vs)
            if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0:
                vs.reverse()
            out.append(vs)
        return out

    before = counts()
    uvl = bm.loops.layers.uv.active
    tag = bm.faces.layers.int.new("vgac_lid")
    report = {"ok": False, "eyes": [], "open_edges_before": before[0], "faces_before": before[2]}

    for eye in job["eyes"]:
        cu, cv = eye["centre"]
        ha, hb, lid = eye["half_u"], eye["half_v"], eye["lid"]
        bm.faces.ensure_lookup_table()
        area, around = [], []
        for f in bm.faces:
            if f[tag]:
                continue
            c = uvw(f.calc_center_median())
            r = math.hypot((c[0] - cu) / ha, (c[1] - cv) / hb)
            if not -NEAR_W_M < c[2] - lid < BEHIND_W_M:
                continue
            if r < 1.0:
                area.append(f)
            if r < 2.2:
                around.append(f)
        flat = [uvw(v.co) for f in around if f not in set(area) for v in f.verts]
        flat = [p for p in flat if abs(p[2] - lid) < 0.02]
        if len(area) < 4 or len(flat) < 12:
            report["eyes"].append({"skipped": "no_surface"})
            continue
        coef = fit_quadric(flat)

        def standing(f, by=STANDING_M):
            u, v, w = uvw(f.calc_center_median())
            return w < quadric(coef, u, v) - by

        # a standing piece that runs far above the eye comes from the hair: kept
        locks, seen = set(), set()
        upright = {f for f in around if standing(f, LOCK_M)}
        for f in upright:
            if f in seen:
                continue
            piece, todo = [], [f]
            seen.add(f)
            while todo:
                g = todo.pop()
                piece.append(g)
                for e in g.edges:
                    for h in e.link_faces:
                        if h in upright and h not in seen:
                            seen.add(h)
                            todo.append(h)
            heights = [uvw(v.co)[1] for g in piece for v in g.verts]
            if max(heights) > cv + LOCK_UP * hb and min(heights) < cv - hb:  # it runs from above to past the eye
                locks.update(piece)
        ease_aside({v for g in locks for v in g.verts}, cu, cv, OPEN_U * ha, OPEN_V * hb)
        gone = set(area) - locks
        gone |= {g for f in gone for v in f.verts for g in v.link_faces if not g[tag] and g not in locks
                 and -NEAR_W_M < uvw(g.calc_center_median())[2] - lid < BEHIND_W_M
                 and math.hypot((uvw(g.calc_center_median())[0] - cu) / ha, (uvw(g.calc_center_median())[1] - cv) / hb) < 1.25
                 and standing(g)}
        if not gone:
            report["eyes"].append({"skipped": "nothing"})
            continue
        close_hole(gone, set(around), locks)
        boundary_before = {e for e in bm.edges if e.is_boundary}
        material = max(gone, key=lambda f: f.calc_area()).material_index
        bmesh.ops.delete(bm, geom=list(gone), context="FACES_ONLY")
        bmesh.ops.delete(bm, geom=[e for e in bm.edges if not e.link_faces], context="EDGES")
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        rim = [e for e in bm.edges if e.is_boundary and e not in boundary_before]
        loops = loops_of(rim)
        if not loops:
            report["reason"] = "no_hole"
            break

        u0, v0, side = eye["rect"]
        reach = eye["reach"]

        def tex(v):
            u, vv = uvw(v.co)[:2]
            return (u0 + min(max((u - cu) / (2 * reach) + 0.5, 0.0), 1.0) * side,
                    v0 + min(max((vv - cv) / (2 * reach) + 0.5, 0.0), 1.0) * side)

        made = []
        for ring in loops:
            patch = fill(ring, coef)
            if patch is None:  # an overhanging rim: filled edge to edge instead
                ids = set(ring)
                edges = [e for e in bm.edges if e.is_boundary and e.verts[0] in ids and e.verts[1] in ids]
                filled = bmesh.ops.holes_fill(bm, edges=edges, sides=0)["faces"]
                for face in bmesh.ops.triangulate(bm, faces=filled)["faces"]:
                    face[tag] = 1
                    face.smooth = True
                    face.material_index = material
                    for loop in face.loops:
                        loop[uvl].uv = tex(loop.vert)
                    made.append(face)
                continue
            for vs in patch:
                try:
                    face = bm.faces.new(vs)
                except ValueError:
                    continue
                face[tag] = 1
                face.smooth = True
                face.material_index = material
                for loop in face.loops:
                    loop[uvl].uv = tex(loop.vert)
                made.append(face)
        live = [f for f in made if f.is_valid]
        inner_edges = [e for e in {e for f in live for e in f.edges} if len(e.link_faces) == 2 and all(f[tag] for f in e.link_faces)]
        bmesh.ops.beautify_fill(bm, faces=live, edges=inner_edges)
        report["eyes"].append({"removed": len(gone), "added": len(made), "loops": len(loops), "locks": len(locks)})

    after = counts()
    report.update(open_edges_after=after[0], over_shared_after=after[1], faces_after=after[2])
    done = any("added" in e for e in report["eyes"])
    if done and "reason" not in report and after[0] <= before[0] and after[1] <= before[1]:
        bm.faces.ensure_lookup_table()
        bm.normal_update()
        kinds = [f[tag] for f in bm.faces]
        was = [None if f[tag] else [loop[kept_n].copy() for loop in f.loops] for f in bm.faces]
        smooth = [v.normal.copy() for v in bm.verts]
        bm.verts.index_update()
        of_loop = [[loop.vert.index for loop in f.loops] for f in bm.faces]
        bm.faces.layers.int.remove(tag)
        bm.loops.layers.float_vector.remove(kept_n)
        bm.to_mesh(body.data)
        me = body.data
        me.update()
        normals = [None] * len(me.loops)
        for i, poly_ in enumerate(me.polygons):
            for k, li in enumerate(poly_.loop_indices):
                normals[li] = smooth[of_loop[i][k]] if kinds[i] else was[i][k].normalized()
        me.normals_split_custom_set(normals)
        bpy.ops.object.select_all(action="SELECT")
        bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True, export_apply=True)
        report["ok"] = True
    else:
        report.setdefault("reason", "nothing" if not done else "not_closed")
    bm.free()
    if report_path:
        with open(report_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print("LIDFINS_OK" if report["ok"] else "LIDFINS_SKIPPED", report.get("reason", ""))


if __name__ == "__main__":
    main()
