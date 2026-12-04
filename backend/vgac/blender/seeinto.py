"""How much of a model's inside shows through small holes (used by mesh_health.py inside Blender).

Parallel views from 16 directions all round. A viewed point counts as inside when fewer than ENCLOSED of the rays leaving
its seen side get away from the model and the wall behind it is paper thin (THIN): the inner wall of a hollow shell,
reached through a gap. A deep crevice on a solid part is enclosed too, but has the solid behind it. The result is such
points as a share of all viewed points, which stays near zero on a whole model, windows and recesses included.
"""
import math
import random

from mathutils import Vector
from mathutils.bvhtree import BVHTree

PIXELS = 110       # rays along each side of a view
SPHERE_RAYS = 96   # directions tried from a viewed point; those on its seen side are used
ENCLOSED = 0.06    # a point from which a smaller share of rays gets away is inside
THIN = 0.006       # a wall is paper thin when its other face is nearer behind than this, as a share of the largest side
LIFT = 2e-4        # rays start this far off the surface, as a share of the largest side
NUDGE = (0.5137, 0.4871)  # where in its cell a view ray goes: off centre, so rays do not run exactly along straight edges
YAWS, PITCHES = 8, (0.0, 0.45)


def share(verts, tris):
    """verts: Vectors; tris: index triples. The share of viewed points that are inside, 0 to 1."""
    lo = Vector([min(v[i] for v in verts) for i in range(3)])
    hi = Vector([max(v[i] for v in verts) for i in range(3)])
    centre, size, span = (lo + hi) / 2, max(hi - lo), (hi - lo).length
    tree = BVHTree.FromPolygons(verts, tris, all_triangles=True)
    rnd = random.Random(0)
    sphere = [Vector((rnd.gauss(0, 1), rnd.gauss(0, 1), rnd.gauss(0, 1))).normalized() for _ in range(SPHERE_RAYS)]
    known = {}

    def inside(face, normal, side):
        if (face, side) not in known:
            a, b, c = (verts[i] for i in tris[face])
            start = (a + b + c) / 3 + normal * size * LIFT
            rays = [d for d in sphere if d.dot(normal) >= 0.1]
            needed, away = ENCLOSED * len(rays), 0
            for d in rays:
                away += tree.ray_cast(start, d)[0] is None
                if away >= needed:
                    break
            thin = False
            if away < needed:
                back = tree.ray_cast((a + b + c) / 3 - normal * size * 1e-5, -normal)[3]
                thin = back is not None and back < size * THIN
            known[(face, side)] = thin
        return known[(face, side)]

    viewed = hidden = 0
    for pitch in PITCHES:
        for k in range(YAWS):
            yaw = k * 2 * math.pi / YAWS
            back = Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
            right = back.cross(Vector((0, 0, 1))).normalized()
            up = right.cross(back).normalized()
            for i in range(PIXELS):
                for j in range(PIXELS):
                    start = centre + back * span * 2 + right * ((i + NUDGE[0]) / PIXELS - 0.5) * span + up * ((j + NUDGE[1]) / PIXELS - 0.5) * span
                    hit, normal, face, _ = tree.ray_cast(start, -back)
                    if hit is None:
                        continue
                    side = normal.dot(back) < 0
                    viewed += 1
                    hidden += inside(face, -normal if side else normal, side)
    return hidden / viewed if viewed else 0.0
