"""Blender headless: game-ready prep of a textured low-poly GLB.

Run: blender -b --python prep.py -- <in.glb> <out.glb> <asset_name> [--size 1.8] [--size-axis height|horizontal|longest]
     [--yaw 0] [--symmetric] [--pivot base|center|corner] [--smooth-angle 60] [--shading smooth|flat] [--budget N]
     [--maps maps.json] [--tex 2048] [--padding 8] [--margin 16] [--rebake auto|always|never] [--category id]
     [--detail-source sculpt.glb]
     [--grid 1] [--grid-footprint auto|1x1|2x1|2x2|4x1|4x4] [--grid-height auto|0.5|1|3|4] [--tiling out.png]
     [--protect-head 0.13 --head-gain 2 [--hand-gain 2]]
     (--height H is the old form of --size H --size-axis height)

Grid (G15, scenery): with --grid, after the turn and the size, the piece is scaled per side onto the grid by
gridfit.plan_fit (width and depth to whole grid steps, height to half steps, thin sides left alone, at most 15
percent per side), the pivot goes on the minimum corner (glTF and Unity: lowest X, lowest Z, Y = 0; Blender: lowest
x, highest y, lowest z), and after the cleanup the snapped sides are trued up onto their targets (cleanup can move a
bound by a millimetre or two). The report gains "grid" (the plan, the measured fit and the tiling gap). With --tiling,
a Workbench picture of three copies in a row (walls) or a 3 by 3 block (floors) is rendered there after the export.

Re-bake (G05, rebake.py): with --maps (a JSON file {key: png} of the mesh stage's base_color, metallic, roughness,
normal and ao), a copy of the mesh is kept as the bake source after it is turned, scaled, moved and (when asked)
symmetrized. When the surface then changes (symmetrize, or the budget decimation) or --rebake always, every map is
baked again from that copy onto the final mesh and written next to <out> as <key>.png; after symmetrize the texture
layout is first re-packed so the half of the atlas symmetrize leaves empty is used again. The report records
rebaked, rebake_reason and rebake_seconds.

Detail source (vgac/ultra_detail.py): with --detail-source (a dense sculpt of the same model, in the input GLB's own
coordinates) and --maps, the sculpt is imported beside the model, given every turn, scale and move the model gets, and
the re-bake always runs (reason "ultra_detail"): the normal map is baked from the sculpt's surface onto the final mesh,
and the other maps from the mesh stage's copy as before. The sculpt is removed before the export.

Weighted decimation (vgac/headtris.py, headweight.py): with --protect-head SHARE, the budget decimation keeps the head
(the top SHARE of the height) at about --head-gain times the triangles an even decimation would leave it. If that
fails, or the count is still over the budget, the plain decimation runs. The report always records head_triangles
(the final model's triangles in the top 13 percent of its height) and, when the weighted decimation ran,
head_weighted, head_triangles_even, head_triangles_source, head_weight_factor and head_weight_seconds.

Does, in order: import; join meshes; apply transforms; turn about the up axis by --yaw degrees (counter-clockwise seen
from above, so the concept's front ends up facing Blender -Y, which is +Z in glTF and Unity); scale uniformly so the
bounding-box extent on the size axis equals --size (height: Z; horizontal: the larger of X and Y; longest: the largest
of all three); move the pivot (base centre or bounding-box centre) to the origin; weld vertices split along UV chart
borders; optional symmetrize across X; smooth shading with auto-smooth at the crease angle, or with --shading flat (the low-poly recipe)
flat shading, every face its own normal, which the glTF export writes as split vertices; measure the shape loss
(shapeloss.py, WP-16: the pre-reduction copy against the final mesh, distances as shares of the height; metrics only);
export GLB; write <out>_report.json with triangle count, dimensions, the measured size, bone count, a manifold check
and the shape_loss block.
"""
import json
import math
import os
import sys
import time

import bmesh
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common  # noqa: E402  (shared helpers next to this script)
import densemesh  # noqa: E402  (pure maths next to this script)
import fillmend  # noqa: E402  (pure maths next to this script)
import gridfit  # noqa: E402  (pure maths next to this script)
import headweight  # noqa: E402
import outline  # noqa: E402  (pure maths next to this script)
import rebake  # noqa: E402
import shapeloss  # noqa: E402  (pure maths next to this script)
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

argv = _common.after_double_dash()
src, dst, name = os.path.abspath(argv[0]), os.path.abspath(argv[1]), argv[2]

legacy_height = _common.opt("--height", None)
size_m = float(_common.opt("--size", legacy_height if legacy_height is not None else 1.8))
size_axis = _common.opt("--size-axis", "height")
if size_axis not in ("height", "horizontal", "longest"):
    size_axis = "height"
yaw = float(_common.opt("--yaw", 0.0)) % 360
symmetric = _common.flag("--symmetric")
pivot = _common.opt("--pivot", "base")
smooth_angle = float(_common.opt("--smooth-angle", 60.0))
shading = _common.opt("--shading", "smooth")
if shading not in ("smooth", "flat"):
    shading = "smooth"
maps_json = _common.opt("--maps", None)
tex_size = int(_common.opt("--tex", 2048))
padding_px = int(_common.opt("--padding", max(4, tex_size // 256)))
margin_px = int(_common.opt("--margin", max(8, tex_size // 128)))
rebake_mode = _common.opt("--rebake", "auto")
asset_category = _common.opt("--category", "")
detail_path = _common.opt("--detail-source", None)
maps = {}
if maps_json and os.path.isfile(maps_json):
    with open(maps_json) as f:
        maps = {k: v for k, v in json.load(f).items() if v and os.path.isfile(v)}
grid_arg = _common.opt("--grid", None)
grid_m = gridfit.grid_value(grid_arg) if grid_arg is not None else None
grid_footprint = _common.opt("--grid-footprint", "auto")
grid_height = _common.opt("--grid-height", "auto")
tiling_png = _common.opt("--tiling", None)
protect_head = float(_common.opt("--protect-head", 0) or 0)
head_gain = float(_common.opt("--head-gain", 2.0))
hand_gain = float(_common.opt("--hand-gain", 0) or 0)
if grid_m is not None:
    pivot = "corner"
os.makedirs(os.path.dirname(dst), exist_ok=True)

_common.open_glb(src)
meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
arms = [o for o in bpy.context.scene.objects if o.type == "ARMATURE"]
if not meshes:
    raise SystemExit("no mesh")
mesh = meshes[0]
if len(meshes) > 1:
    bpy.ops.object.select_all(action="DESELECT")
    for m in meshes:
        m.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.join()
arm = arms[0] if arms else None
root = arm if arm else mesh

bpy.ops.object.select_all(action="DESELECT")
root.select_set(True)
mesh.select_set(True)
bpy.context.view_layer.objects.active = root
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)


def import_detail(path):
    """The detail sculpt as one mesh object with its transforms applied, or None when it cannot be read. Imported after
    the model's own transforms are applied, so both start in the same (glTF-converted) coordinates."""
    before = set(bpy.data.objects)
    try:
        _common.import_glb(path)
    except Exception as exc:  # the bake then takes the normal map from the mesh stage's copy, as without the sculpt
        print("DETAIL import failed:", exc)
        return None
    new = [o for o in bpy.data.objects if o not in before]
    parts = [o for o in new if o.type == "MESH"]
    for o in new:
        if o.type != "MESH":
            bpy.data.objects.remove(o, do_unlink=True)
    if not parts:
        return None
    bpy.ops.object.select_all(action="DESELECT")
    for o in parts:
        o.parent = None
        o.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    if len(parts) > 1:
        bpy.ops.object.join()
    obj = bpy.context.view_layer.objects.active
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    obj.name = "vgac_detail_source"
    obj.data.materials.clear()
    bpy.ops.object.shade_smooth()  # the sculpt's own surface, not its facets, is what the normal bake should read
    bpy.ops.object.select_all(action="DESELECT")
    return obj


detail_obj = import_detail(detail_path) if (detail_path and maps and rebake_mode != "never" and os.path.isfile(detail_path)) else None


def detail_follow(matrix):
    """Give the detail sculpt the same change the model just got (its mesh data, directly)."""
    if detail_obj is not None:
        detail_obj.data.transform(matrix)
        detail_obj.data.update()


def bounds():
    pts = [mesh.matrix_world @ Vector(c) for c in mesh.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    return lo, hi


def extent(lo, hi):
    d = hi - lo
    if size_axis == "horizontal":
        return max(d.x, d.y)
    if size_axis == "longest":
        return max(d.x, d.y, d.z)
    return d.z


def mesh_arrays(obj):
    """World-space vertex positions (V, 3) and loop triangles (T, 3) of a mesh object, as numpy arrays."""
    me = obj.data
    me.calc_loop_triangles()
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    tris = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
    me.loop_triangles.foreach_get("vertices", tris)
    m = np.array(obj.matrix_world, dtype=float)
    world = co.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3]
    return world, tris.reshape(-1, 3)


def dense(me):
    """Whether the mesh is past the size where per-face Python loops take gigabytes and minutes (densemesh.py)."""
    return len(me.loops) // 3 > densemesh.DENSE_TRIANGLES


def topology(me):
    """(vertex positions, loop vertex, loop edge, face start, face total) of mesh data as numpy arrays."""
    co = np.empty(len(me.vertices) * 3, dtype=np.float32)
    me.vertices.foreach_get("co", co)
    loop_vertex = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("vertex_index", loop_vertex)
    loop_edge = np.empty(len(me.loops), dtype=np.int64)
    me.loops.foreach_get("edge_index", loop_edge)
    start = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_start", start)
    total = np.empty(len(me.polygons), dtype=np.int64)
    me.polygons.foreach_get("loop_total", total)
    return co.reshape(-1, 3).astype(float), loop_vertex, loop_edge, start, total


def mesh_tree(obj, verts, tris):
    """A ray and nearest-point tree of the mesh. A dense one is built from the object inside Blender, not from Python
    lists of every point and face (the object's transforms are applied, so it is in world space)."""
    if dense(obj.data) and obj.matrix_world == Matrix.Identity(4):
        return BVHTree.FromObject(obj, bpy.context.evaluated_depsgraph_get())
    return BVHTree.FromPolygons(verts.tolist(), tris.tolist(), all_triangles=True)


def nearest_distances(tree, points):
    """The distance from each point (an (n, 3) array) to the nearest surface point of a BVH tree."""
    out = np.empty(len(points))
    for i, p in enumerate(points.tolist()):
        out[i] = tree.find_nearest(p)[3]
    return out


def measure_shape_loss(pre_obj, fin_obj):
    """The shape_loss block (WP-16): the copy from before the reduction against the final mesh, both ways."""
    t0 = time.perf_counter()
    pre_v, pre_t = mesh_arrays(pre_obj)
    fin_v, fin_t = mesh_arrays(fin_obj)
    tree_pre = mesh_tree(pre_obj, pre_v, pre_t)
    tree_fin = mesh_tree(fin_obj, fin_v, fin_t)
    block = shapeloss.measure(pre_v, pre_t, fin_v, fin_t,
                              lambda p: nearest_distances(tree_fin, p),
                              lambda p: nearest_distances(tree_pre, p))
    block["seconds"] = round(time.perf_counter() - t0, 2)
    return block


def measure_outline(pre_obj, fin_obj):
    """The outline block (WP-16 follow-up): both meshes drawn as silhouettes from fixed views and compared."""
    t0 = time.perf_counter()
    pre_v, pre_t = mesh_arrays(pre_obj)
    fin_v, fin_t = mesh_arrays(fin_obj)
    tree_pre = mesh_tree(pre_obj, pre_v, pre_t)
    tree_fin = mesh_tree(fin_obj, fin_v, fin_t)
    block = outline.measure(tree_pre, tree_fin, pre_v, fin_v)
    block["seconds"] = round(time.perf_counter() - t0, 2)
    return block


fill_report = {"fill_faces": 0, "fill_mended": 0, "fill_unmended": 0, "normals_turned_back": 0}


def fill_holes_mended(sides):
    """bpy.ops.mesh.fill_holes in edit mode, then the new faces' texture corners mended (blender/fillmend.py): a new
    face with an edge stretched across the texture is laid flat at its own shape and placed beside a face that is
    already right, across the edge they share. The faces themselves are not changed. The new faces are told by their
    corner sets (the fill reuses freed face slots and copies face data from the neighbours, so neither the index nor a
    face layer tells them apart)."""
    me = mesh.data
    large = dense(me)
    if large:  # the faces before and after, read from the mesh data (no new vertices, so the corner sets match)
        def keys():
            bpy.ops.object.mode_set(mode="OBJECT")
            _, loop_vertex, _, start, total = topology(me)
            bpy.ops.object.mode_set(mode="EDIT")
            return densemesh.face_keys(loop_vertex, start, total)

        before = keys()
        bpy.ops.mesh.fill_holes(sides=sides)
        added = np.flatnonzero(~np.isin(keys(), before))
        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()
        new = [bm.faces[int(i)] for i in added]
    else:
        bm = bmesh.from_edit_mesh(me)
        bm.verts.index_update()
        old = {frozenset(v.index for v in f.verts) for f in bm.faces}
        bpy.ops.mesh.fill_holes(sides=sides)
        bm = bmesh.from_edit_mesh(me)
        bm.verts.index_update()
        new = [f for f in bm.faces if frozenset(v.index for v in f.verts) not in old]
    uv = bm.loops.layers.uv.active
    fill_report["fill_faces"] += len(new)
    if not new or uv is None:
        return

    def corners(f):
        return (np.array([lp.vert.co[:] for lp in f.loops]), np.array([lp[uv].uv[:] for lp in f.loops]))

    is_new = set(new)
    if large:  # the usual stretch from an even sample, and only the faces round the new ones count as used texture
        bm.faces.ensure_lookup_table()
        sample = (bm.faces[i] for i in range(0, len(bm.faces), max(1, len(bm.faces) // 20000)))
        around = {g for f in new for v in f.verts for g in v.link_faces}
    else:
        sample = around = bm.faces
    median = fillmend.median_ratio([fillmend.edge_ratios(*corners(f)) for f in sample if f not in is_new])
    todo = {f for f in new if fillmend.is_wrong(*corners(f), median)}
    cover = fillmend.Coverage()
    for f in around:
        if f not in todo:
            cover.add(corners(f)[1])
    mended = 0
    progress = True
    while todo and progress:  # outward from the faces that are right, one ring at a time
        progress = False
        for f in sorted(todo, key=lambda g: g.index):
            pts = corners(f)[0]
            loops = list(f.loops)
            best = None  # (texels already used under it, texture corners): the placement over the fewest
            for i, lp in enumerate(loops):
                a, b = lp.vert, loops[(i + 1) % len(loops)].vert  # lp.edge runs from this corner to the next
                for anchor in (g for g in lp.edge.link_faces if g is not f and g not in todo):
                    ua = next((x[uv].uv[:] for x in anchor.loops if x.vert is a), None)
                    ub = next((x[uv].uv[:] for x in anchor.loops if x.vert is b), None)
                    rest = [x[uv].uv[:] for x in anchor.loops if x.vert is not a and x.vert is not b]
                    if ua is None or ub is None or not rest:
                        continue
                    got = fillmend.place_polygon(pts, i, (i + 1) % len(loops), ua, ub, np.mean(rest, axis=0))
                    if got is None or fillmend.is_wrong(pts, got, median):
                        continue
                    n_over = cover.over(got)
                    if best is None or n_over < best[0]:
                        best = (n_over, got)
            if best is None:
                continue
            for x, t in zip(loops, best[1]):
                x[uv].uv = (float(t[0]), float(t[1]))
            cover.add(best[1])
            todo.discard(f)
            mended += 1
            progress = True
    fill_report["fill_mended"] += mended
    fill_report["fill_unmended"] += len(todo)
    bmesh.update_edit_mesh(me)


def _shells(bm):
    """The faces of each connected piece (faces joined across edges)."""
    seen, out = set(), []
    for first in bm.faces:
        if first in seen:
            continue
        seen.add(first)
        stack, shell = [first], []
        while stack:
            f = stack.pop()
            shell.append(f)
            for e in f.edges:
                for g in e.link_faces:
                    if g not in seen:
                        seen.add(g)
                        stack.append(g)
        out.append(shell)
    return out


def _signed_volume(faces):
    total, o = 0.0, faces[0].verts[0].co
    for f in faces:
        pts = [v.co - o for v in f.verts]
        total += sum(pts[0].dot(pts[i].cross(pts[i + 1])) for i in range(1, len(pts) - 1))
    return total / 6.0


def normals_outward():
    """normals_make_consistent(inside=False) in edit mode, then every closed piece that faced outward before it and faces
    inward after it is turned back. Blender decides which way is out from the surface point farthest from the middle,
    which on a thin double-walled piece can belong to the inner wall, and then the whole piece comes out inside out."""
    me = mesh.data
    if dense(me):
        return _normals_outward_dense()
    bm = bmesh.from_edit_mesh(me)
    bm.faces.index_update()
    was_out = [[f.index for f in shell] for shell in _shells(bm)
               if all(len(e.link_faces) > 1 for f in shell for e in f.edges) and _signed_volume(shell) > 0]
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bm = bmesh.from_edit_mesh(me)
    bm.faces.ensure_lookup_table()
    turned = [shell for shell in ([bm.faces[i] for i in ids] for ids in was_out) if _signed_volume(shell) < 0]
    if turned:
        bmesh.ops.reverse_faces(bm, faces=[f for shell in turned for f in shell])
        bmesh.update_edit_mesh(me)
    fill_report["normals_turned_back"] += len(turned)


def _normals_outward_dense():
    """normals_outward for a dense mesh: the pieces and their volumes from numpy, bmesh only to turn pieces back."""
    me = mesh.data

    def read():
        bpy.ops.object.mode_set(mode="OBJECT")
        arrays = topology(me)
        edges = len(me.edges)
        bpy.ops.object.mode_set(mode="EDIT")
        return arrays, edges

    (co, loop_vertex, loop_edge, start, total), edges = read()
    _, was_out = densemesh.outward_pieces(co, loop_vertex, loop_edge, start, total, edges)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    (co, loop_vertex, loop_edge, start, total), edges = read()
    labels = densemesh.shells(loop_edge, total)
    volume = densemesh.signed_volumes(co, loop_vertex, start, total, labels)
    turned = was_out[volume[was_out] < 0]
    if len(turned):
        bm = bmesh.from_edit_mesh(me)
        bm.faces.ensure_lookup_table()
        bmesh.ops.reverse_faces(bm, faces=[bm.faces[int(i)] for i in np.flatnonzero(np.isin(labels, turned))])
        bmesh.update_edit_mesh(me)
    fill_report["normals_turned_back"] += len(turned)


def drop_object(obj):
    """Remove a helper object and its mesh data, so the export (which takes the whole selection) never sees it."""
    me = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


if yaw:
    root.rotation_mode = "XYZ"  # glTF imports use quaternions, which ignore rotation_euler
    root.rotation_euler = (0.0, 0.0, math.radians(yaw))
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=False)
    detail_follow(Matrix.Rotation(math.radians(yaw), 4, "Z"))

lo, hi = bounds()
s = size_m / max(1e-6, extent(lo, hi))
root.scale = (s, s, s)
bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
detail_follow(Matrix.Scale(s, 4))
grid_plan = None
if grid_m is not None:
    lo, hi = bounds()
    grid_dims_before = [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z]
    grid_plan = gridfit.plan_fit(grid_dims_before, grid_m, grid_footprint, grid_height)
    root.scale = tuple(grid_plan["scale"])
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    detail_follow(Matrix.Diagonal((*[float(v) for v in grid_plan["scale"]], 1.0)))


def corner(lo, hi):
    """The minimum corner in glTF and Unity terms (lowest X, lowest Z, ground): Blender lowest x, highest y, lowest z."""
    return Vector((lo.x, hi.y, lo.z))


lo, hi = bounds()
if pivot == "center":
    base = (lo + hi) / 2
elif pivot == "corner":
    base = corner(lo, hi)
else:
    base = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, lo.z))
root.location -= base
if arm is not None and mesh.parent is None:
    mesh.location -= base
bpy.ops.object.transform_apply(location=True, rotation=False, scale=False)
detail_follow(Matrix.Translation(-base))
lo, hi = bounds()

mesh.name = name
mesh.data.name = name

# Weld vertices split along UV chart borders by the unwrapper (UVs are per-loop, so they survive the merge).
bpy.ops.object.select_all(action="DESELECT")
mesh.select_set(True)
bpy.context.view_layer.objects.active = mesh
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="SELECT")
bpy.ops.mesh.remove_doubles(threshold=0.00001)
bpy.ops.object.mode_set(mode="OBJECT")

# Shape loss (WP-16): the same surface before the mirroring and the reduction, measured against the final mesh below,
# then removed. Taken before the mirror so a half the mirror replaced shows in the report.
shape_source = rebake.copy_object(mesh, "vgac_shape_source")

if symmetric:
    # Only the model goes into edit mode: the copy above is selected too and would be mirrored with it.
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.symmetrize(direction="POSITIVE_X", threshold=0.001)
    # Symmetrize leaves a few non-manifold edges and tiny gaps on the mirror plane: weld them and fill small holes.
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.0005)
    bpy.ops.mesh.select_all(action="SELECT")
    fill_holes_mended(8)
    bpy.ops.mesh.select_all(action="SELECT")
    normals_outward()
    bpy.ops.object.mode_set(mode="OBJECT")
    lo, hi = bounds()  # the size report reads the mirrored model, not the one before it

# The bake source: the mesh as the 3D builder painted it, turned, scaled and moved like the final mesh and, when
# symmetrized, already mirrored (its mirrored half samples the kept half's texels, so the colours and the bumps match
# the symmetric shape exactly instead of being fetched from the original, lopsided surface).
bake_source = rebake.copy_object(mesh, "vgac_bake_source") if maps and rebake_mode != "never" else None
# Triangle budget: symmetrize and welding can push the count over the platform budget; decimate back to it.
budget = int(_common.opt("--budget", 0))
mesh.data.calc_loop_triangles()
triangles_before_budget = len(mesh.data.loop_triangles)
decimated = bool(budget and len(mesh.data.loop_triangles) > budget)
head_report = {}


def plain_decimate():
    mod = mesh.modifiers.new("budget", "DECIMATE")
    mesh.data.calc_loop_triangles()
    mod.ratio = budget / len(mesh.data.loop_triangles) * 0.995
    mod.use_collapse_triangulate = True
    if symmetric:
        # Keep the mirror plane: collapses across it leave faces straddling x = 0 whose UVs fold over themselves,
        # and the re-bake then shows a bright or dark patch along the centre line (seen on the knight's nose).
        mod.use_symmetry = True
        mod.symmetry_axis = "X"
    bpy.ops.object.modifier_apply(modifier="budget")


if decimated:
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    weighted = False
    if protect_head > 0:
        try:
            head_report = headweight.decimate(mesh, budget / len(mesh.data.loop_triangles) * 0.995, protect_head, head_gain, symmetric, hand_gain)
            weighted = True
        except Exception as exc:  # the plain decimation below still brings the model to the budget
            for m in [m for m in mesh.modifiers if m.name == "budget"]:
                mesh.modifiers.remove(m)
            g = mesh.vertex_groups.get(headweight.GROUP)
            if g is not None:
                mesh.vertex_groups.remove(g)
            head_report = {"head_weight_error": str(exc)[:300]}
    if not weighted:
        plain_decimate()
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.00001)
    bpy.ops.object.mode_set(mode="OBJECT")
    mesh.data.calc_loop_triangles()
    if len(mesh.data.loop_triangles) > budget:
        # Never hand on a model over the budget: decimate again, plainly.
        plain_decimate()
        head_report["head_weight_second_pass"] = True
    head_report["head_weighted"] = weighted

# Final manifold cleanup: weld the remaining non-manifold vertices a little more aggressively, fill small holes,
# drop loose geometry. Done last so it also covers artefacts from the budget decimation.
bpy.ops.object.mode_set(mode="EDIT")
bpy.ops.mesh.select_all(action="DESELECT")
bpy.ops.mesh.select_mode(type="VERT")
bpy.ops.mesh.select_non_manifold()
bpy.ops.mesh.remove_doubles(threshold=0.002, use_unselected=False)
bpy.ops.mesh.select_all(action="SELECT")
fill_holes_mended(12)
bpy.ops.mesh.delete_loose()
bpy.ops.mesh.select_all(action="SELECT")
normals_outward()
bpy.ops.object.mode_set(mode="OBJECT")

reasons = [r for r, on in (("symmetrize", symmetric), ("decimate", decimated), ("asked", rebake_mode == "always"),
                            ("ultra_detail", detail_obj is not None)) if on]
if bake_source is not None and reasons:
    rebake.triangulate(mesh)  # before the auto-smooth modifier, so the bake and the export see the same triangles

# Smooth shading, split only at hard edges above the crease angle; or flat (every face its own normal).
bpy.ops.object.select_all(action="DESELECT")
mesh.select_set(True)
bpy.context.view_layer.objects.active = mesh
if shading == "flat":
    for mod in [m for m in mesh.modifiers if m.type == "NODES" and "Smooth" in m.name]:
        mesh.modifiers.remove(mod)
    if mesh.data.has_custom_normals:
        bpy.ops.mesh.customdata_custom_splitnormals_clear()
    bpy.ops.object.shade_flat()
else:
    bpy.ops.object.shade_smooth()
    try:
        bpy.ops.object.shade_auto_smooth(angle=math.radians(smooth_angle))
    except Exception:
        pass

# Re-bake (G05) when the surface the maps were baked on changed, or when asked.
bake_report = {"rebaked": False, "rebake_reason": None, "rebake_seconds": 0.0}
if bake_source is not None and reasons:
    bake_report = rebake.rebake(bake_source, mesh, maps, os.path.dirname(dst), tex_size, padding_px, margin_px,
                                repack=symmetric, category=asset_category, normal_source=detail_obj)
    bake_report["rebake_reason"] = ", ".join(reasons)
elif bake_source is not None:
    bpy.data.objects.remove(bake_source, do_unlink=True)
if detail_obj is not None:
    bake_report["detail_source_faces"] = len(detail_obj.data.polygons)
    drop_object(detail_obj)  # never exported

grid_report = None
if grid_plan is not None:
    # True-up: welding, hole filling and decimation can move a bound by a millimetre or two; scale the snapped sides
    # back onto their targets (never more than gridfit.TRUE_UP_MAX) and put the corner back on the origin.
    bpy.context.view_layer.update()
    lo2, hi2 = bounds()
    d = hi2 - lo2
    states = [sd["state"] for sd in grid_plan["sides"]]
    f = [1.0, 1.0, 1.0]
    for i in range(3):
        t = grid_plan["dims"][i]
        if states[i] == "snapped" and d[i] > 0 and abs(t / d[i] - 1.0) <= gridfit.TRUE_UP_MAX:
            f[i] = t / d[i]
    mesh.data.transform(Matrix.Diagonal((f[0], f[1], f[2], 1.0)))
    mesh.data.update()
    bpy.context.view_layer.update()
    lo2, hi2 = bounds()
    mesh.data.transform(Matrix.Translation(-corner(lo2, hi2)))
    mesh.data.update()
    bpy.context.view_layer.update()
    lo, hi = bounds()
    final = [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z]
    kind = gridfit.piece_kind(final)
    judged = gridfit.judge_fit(final, states, grid_m, grid_plan["dims"])
    tiles = gridfit.tile_layout(kind, final, states, grid_m)
    grid_report = {
        "grid_m": grid_m, "footprint_choice": grid_footprint, "height_choice": grid_height,
        "dims_before_m": grid_dims_before,
        "lead_scale": grid_plan["lead"], "scale": grid_plan["scale"], "true_up": f,
        "targets_m": grid_plan["dims"], "states": states, "cells": grid_plan["cells"], "footprint": grid_plan["footprint"],
        "height_m": final[2], "kind": kind, "dims_m": final, "fit": judged["fit"], "off_side": judged["off_side"],
        "off_size_m": judged["off_size"], "errors_m": judged["errors"], "tile_offsets": tiles["offsets"],
        "tile_axes": tiles["axes"], "tile_pitch_m": tiles["pitch"], "tile_gap_cm": tiles["gap_cm"],
    }

# Shape loss (WP-16, metrics only): the nearest-surface distances both ways, against the copy from before the reduction.
shape_report = {}
try:
    shape_report["shape_loss"] = measure_shape_loss(shape_source, mesh)
except Exception as exc:  # a metric, never a reason to fail prep
    shape_report["shape_loss_error"] = str(exc)[:300]
try:
    shape_report["outline"] = measure_outline(shape_source, mesh)
except Exception as exc:  # a warning-only check: never a reason to fail prep
    shape_report["outline_error"] = str(exc)[:300]
drop_object(shape_source)

mesh.data.calc_loop_triangles()
if dense(mesh.data):
    non_manifold, boundary = densemesh.edge_counts(topology(mesh.data)[2], len(mesh.data.edges))
    areas = np.empty(len(mesh.data.polygons), dtype=np.float32)
    mesh.data.polygons.foreach_get("area", areas)
    degenerate = int((areas < 1e-12).sum())
else:
    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    non_manifold = sum(1 for e in bm.edges if not e.is_manifold)
    boundary = sum(1 for e in bm.edges if e.is_boundary)
    degenerate = sum(1 for f in bm.faces if f.calc_area() < 1e-12)
    bm.free()
report = {
    "asset": name,
    "size_m": size_m,
    "size_axis": size_axis,
    "size_extent_m": extent(lo, hi),
    "yaw_deg": yaw,
    "height_m": hi.z - lo.z,
    "symmetric": symmetric,
    "pivot": pivot,
    "smooth_angle": smooth_angle,
    "shading": shading,
    "triangles": len(mesh.data.loop_triangles),
    "vertices": len(mesh.data.vertices),
    "uv_layers": len(mesh.data.uv_layers),
    "materials": len(mesh.data.materials),
    "bones": len(arm.data.bones) if arm else 0,
    "non_manifold_edges": non_manifold,
    "boundary_edges": boundary,
    "degenerate_faces": degenerate,
    "dims_m": [hi.x - lo.x, hi.y - lo.y, hi.z - lo.z],
    "min_m": [lo.x, lo.y, lo.z],
    "max_m": [hi.x, hi.y, hi.z],
    "decimated": decimated,
    "triangles_before_budget": triangles_before_budget,
    **head_report,
    # after the clean-up below the decimation: the final model's head (top 13 percent of the height, face.find_head)
    "head_triangles": headweight.head_count(mesh.data, headweight.head_cut(mesh, 0.13)[0]),
    **({"hand_triangles_final": headweight.hand_count(mesh.data, headweight.hand_zones(mesh))} if hand_gain > 0 else {}),
    "texture_size": tex_size,
    **bake_report,
    **shape_report,
    **fill_report,
}
if grid_report is not None:
    report["grid"] = grid_report

bpy.ops.object.select_all(action="SELECT")
bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True, export_apply=True)
report["glb"] = dst


def render_tiling(path, offsets, res=768):
    """"How it tiles" (plan 3.8 A4): linked copies of the piece at the grid pitch, Workbench, three-quarter view from
    the front-left and above, with object outlines so the joins show. Runs after the export, so the copies never
    reach the GLB."""
    scene = bpy.context.scene
    objs = [mesh]
    for dx, dy in offsets[1:]:
        o = mesh.copy()
        o.location = (dx, dy, 0.0)
        scene.collection.objects.link(o)
        objs.append(o)
    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo_t = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi_t = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    centre = (lo_t + hi_t) / 2
    radius = max(1e-3, (hi_t - lo_t).length / 2)
    cam_data = bpy.data.cameras.new("vgac_tiling_cam")
    cam_data.lens = 50
    cam = bpy.data.objects.new("vgac_tiling_cam", cam_data)
    scene.collection.objects.link(cam)
    direction = Vector((-0.55, -0.8, 0.65)).normalized()  # front (-y) left (-x) and above
    dist = radius / math.sin(cam_data.angle / 2) * 1.05
    cam.location = centre + direction * dist
    cam.rotation_euler = (centre - cam.location).to_track_quat("-Z", "Y").to_euler()
    cam_data.clip_end = dist * 4
    scene.camera = cam
    world = bpy.data.worlds.new("vgac_tiling_world")
    world.color = (0.82, 0.82, 0.82)
    scene.world = world
    scene.render.engine = "BLENDER_WORKBENCH"
    shading = scene.display.shading
    shading.light = "STUDIO"
    # Light fixed to the world and turned so the front and the top are lit from the camera side.
    shading.use_world_space_lighting = True
    shading.studiolight_rotate_z = math.radians(-35)
    # Textured pieces show their textures (seams in the pattern show at the joins); plain ones alternate two greys in
    # a checker, so each copy's edges and any overlap show.
    textured = any(n.type == "TEX_IMAGE" for m in mesh.data.materials if m and getattr(m, "node_tree", None) for n in m.node_tree.nodes)
    shading.color_type = "TEXTURE" if textured else "OBJECT"
    if not textured:
        # objs[k] sits at offsets[k]: a row of three, or a 3 by 3 block in rows of three.
        for k, o in enumerate(objs):
            cell = (k % 3 + k // 3) if len(offsets) > 3 else k
            o.color = (0.75, 0.72, 0.66, 1.0) if cell % 2 == 0 else (0.45, 0.47, 0.52, 1.0)
    shading.show_object_outline = True
    shading.object_outline_color = (0.1, 0.1, 0.1)
    shading.show_cavity = True
    scene.render.resolution_x = scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    for o in objs[1:]:
        bpy.data.objects.remove(o, do_unlink=True)


if tiling_png and grid_report is not None:
    try:
        render_tiling(os.path.abspath(tiling_png), grid_report["tile_offsets"])
        report["tiling_png"] = os.path.abspath(tiling_png) if os.path.isfile(os.path.abspath(tiling_png)) else None
    except Exception as exc:  # the picture is a help, never a reason to fail prep
        report["tiling_png"] = None
        report["tiling_error"] = str(exc)
with open(os.path.splitext(dst)[0] + "_report.json", "w") as f:
    json.dump(report, f, indent=1)
print("PREP_OK", json.dumps(report))
