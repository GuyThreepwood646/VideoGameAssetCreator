"""Blender headless: a light copy of a dense model to rig (Max detail, vgac/proxyrig.py).

Run: blender -b --python proxy.py -- <in.glb> <out.glb> [--triangles 50000]

The input may be rigged or not. Points doubled at texture seams are welded first (on a rigged model only where the same
bone owns both, so legs parted by joins.py stay apart), then the mesh is decimated with the head and hands keeping more
of their triangles (headweight.py). Skin weights, texture places and the material stay.
"""
import os
import sys


def main():  # pragma: no cover - runs inside Blender
    import bmesh
    import bpy

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import _common
    import headweight

    argv = _common.after_double_dash()
    src, dst = os.path.abspath(argv[0]), os.path.abspath(argv[1])
    target = int(_common.opt("--triangles", 50000))
    _common.open_glb(src)
    scene = bpy.context.scene
    arm = next((o for o in scene.objects if o.type == "ARMATURE"), None)
    meshes = [o for o in scene.objects if o.type == "MESH"]
    mesh = max(meshes, key=lambda o: len(o.data.vertices))
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    armature_mods = [(m.name, m.object) for m in mesh.modifiers if m.type == "ARMATURE"]
    for name, _ in armature_mods:
        mesh.modifiers.remove(mesh.modifiers[name])
    if arm is None:
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    bm = bmesh.new()
    bm.from_mesh(mesh.data)
    found = bmesh.ops.find_doubles(bm, verts=bm.verts[:], dist=0.00001)["targetmap"]
    deform = bm.verts.layers.deform.active
    if arm is not None and deform is not None:
        def owner(v):
            groups = v[deform]
            return max(groups.items(), key=lambda g: g[1])[0] if len(groups) else None

        found = {a: b for a, b in found.items() if owner(a) == owner(b)}
    bmesh.ops.weld_verts(bm, targetmap=found)
    bm.to_mesh(mesh.data)
    bm.free()

    mesh.data.calc_loop_triangles()
    before = len(mesh.data.loop_triangles)
    if before > target:
        headweight.decimate(mesh, target / before, 0.13, 2.0, False, 2.0)
    for name, obj in armature_mods:
        mesh.modifiers.new(name, "ARMATURE").object = obj
    bpy.ops.object.select_all(action="DESELECT")
    mesh.select_set(True)
    if arm is not None:
        arm.select_set(True)
    bpy.context.view_layer.objects.active = mesh
    bpy.ops.export_scene.gltf(filepath=dst, export_format="GLB", use_selection=True, export_apply=False, export_animations=False)
    mesh.data.calc_loop_triangles()
    print("PROXY_OK", before, len(mesh.data.loop_triangles))


if __name__ == "__main__":  # pragma: no cover
    main()
