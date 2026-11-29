"""Build the two planted rigs from the WP-72 Knight_Male reference (read-only input; writes only into <out_dir>).
Run: blender -b --factory-startup --python blender_planted_legs.py -- <Knight_Male.gltf> <out_dir>

planted_pole.glb : planted case 1. Adds a low, unweighted pole bone (PoleLow) off the root, placed away from the ankles.
planted_legs.glb : planted case 2. Adds a real leg pair (ExtraUpperLeg.L/R, ExtraLowerLeg.L/R) off the body, reaching
                   the ground to the side of the ankles, with the leaves carrying their own geometry.
"""
import os
import sys

import bpy

sys.path.insert(0, os.path.join(os.environ["VGAC_REPO"], "backend", "vgac", "blender"))
import _common  # noqa: E402
from mathutils import Vector  # noqa: E402

src, out_dir = [os.path.abspath(a) for a in _common.after_double_dash()[:2]]


def load():
    _common.open_glb(src)
    return [o for o in bpy.context.scene.objects if o.type == "ARMATURE"][0]


def add_bone(arm, name, parent, head, tail):
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    b = eb.new(name)
    b.head = head
    b.tail = tail
    b.parent = eb[parent] if parent else None
    b.use_connect = False
    bpy.ops.object.mode_set(mode="OBJECT")


def export(path):
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=False)


os.makedirs(out_dir, exist_ok=True)

arm = load()
# Planted case 1: a low pole bone with no vertex weights, far from both ankles (Blender Z is up).
add_bone(arm, "PoleLow", "Bone", Vector((0.3, -0.6, 0.25)), Vector((0.3, -0.6, 0.55)))
export(os.path.join(out_dir, "planted_pole.glb"))

def weight_leaf(arm, bone_name, tail_world, side_sign):
    """Give the leaf real weight: the mesh vertices on that side near the ground (or, if none, the one nearest its tail)
    get weight 1.0 in a vertex group named after the bone. Planted case 2 must be weighted."""
    for o in [x for x in bpy.context.scene.objects if x.type == "MESH"]:
        vg = o.vertex_groups.new(name=bone_name)
        mw = o.matrix_world
        chosen = []
        for v in o.data.vertices:
            p = mw @ v.co
            if p.z < 0.5 and side_sign * p.x > 0.4:
                chosen.append(v.index)
        if not chosen:
            best = min(o.data.vertices, key=lambda v: (mw @ v.co - tail_world).length)
            chosen = [best.index]
        vg.add(chosen, 1.0, "REPLACE")


arm = load()
add_bone(arm, "ExtraUpperLeg.L", "Body", Vector((0.25, 0.0, 1.0)), Vector((0.9, 0.0, 0.55)))
add_bone(arm, "ExtraLowerLeg.L", "ExtraUpperLeg.L", Vector((0.9, 0.0, 0.55)), Vector((1.1, 0.0, 0.05)))
add_bone(arm, "ExtraUpperLeg.R", "Body", Vector((-0.25, 0.0, 1.0)), Vector((-0.9, 0.0, 0.55)))
add_bone(arm, "ExtraLowerLeg.R", "ExtraUpperLeg.R", Vector((-0.9, 0.0, 0.55)), Vector((-1.1, 0.0, 0.05)))
weight_leaf(arm, "ExtraLowerLeg.L", Vector((1.1, 0.0, 0.05)), 1)
weight_leaf(arm, "ExtraLowerLeg.R", Vector((-1.1, 0.0, 0.05)), -1)
export(os.path.join(out_dir, "planted_legs.glb"))
print("PLANTED_OK")


# Planted case 3: a weighted leg whose toe and _End leaves are unweighted must still read as a leg.
# The Foot bones are removed so the shins are the only weighted leg bones; unweighted Toe and Toe_End bones are added below
# each shin. The mesh keeps its existing weights (the shins and thighs stay weighted).
def remove_bone(arm, name):
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm.data.edit_bones
    if name in eb:
        eb.remove(eb[name])
    bpy.ops.object.mode_set(mode="OBJECT")


arm = load()
remove_bone(arm, "Foot.L")
remove_bone(arm, "Foot.R")
for side, x in (("L", 1), ("R", -1)):
    shin = "LowerLeg." + side
    add_bone(arm, "Toe." + side, shin, Vector((0.263 * x, 0.038, 0.095)), Vector((0.263 * x, 0.15, 0.03)))
    add_bone(arm, "Toe_End." + side, "Toe." + side, Vector((0.263 * x, 0.15, 0.03)), Vector((0.263 * x, 0.25, 0.02)))
export(os.path.join(out_dir, "planted_toes.glb"))
print("PLANTED_TOES_OK")
