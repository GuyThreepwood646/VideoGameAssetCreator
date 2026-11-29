"""The outline check for a shape edit: the model before and after the edit drawn as outlines from the same views.

    blender -b --python reshape_outline.py -- before.glb after.glb --report out.json

Writes the outline block of the clean-up report (outline.py), the same measure the clean-up makes round its triangle
reduction.
"""
import json
import os
import sys

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common
import outline


def arrays(path):
    """World-space vertex positions and loop triangles of every mesh in a GLB."""
    _common.open_glb(path)
    verts, tris, offset = [], [], 0
    for o in bpy.context.scene.objects:
        if o.type != "MESH":
            continue
        me = o.data
        me.calc_loop_triangles()
        co = np.empty(len(me.vertices) * 3, dtype=np.float32)
        me.vertices.foreach_get("co", co)
        t = np.empty(len(me.loop_triangles) * 3, dtype=np.int64)
        me.loop_triangles.foreach_get("vertices", t)
        m = np.array(o.matrix_world, dtype=float)
        verts.append(co.reshape(-1, 3).astype(float) @ m[:3, :3].T + m[:3, 3])
        tris.append(t.reshape(-1, 3) + offset)
        offset += len(me.vertices)
    return np.concatenate(verts), np.concatenate(tris)


before, after = _common.after_double_dash()[:2]
pre_v, pre_t = arrays(os.path.abspath(before))
fin_v, fin_t = arrays(os.path.abspath(after))
block = outline.measure(BVHTree.FromPolygons(pre_v.tolist(), pre_t.tolist(), all_triangles=True),
                        BVHTree.FromPolygons(fin_v.tolist(), fin_t.tolist(), all_triangles=True), pre_v, fin_v)
with open(os.path.abspath(_common.opt("--report", "reshape_outline.json")), "w", encoding="utf-8") as f:
    json.dump(block, f)
