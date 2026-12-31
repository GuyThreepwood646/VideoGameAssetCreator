# Ported from AssetFurnace (image-to-3dlab), https://github.com/Bingeljell/image-to-3dlab, Apache-2.0; changed for VGAC.
"""A small rigged, animated character for soft motion tests: real GLB bytes, no Blender.

A closed box column 1.8 m tall. Its lower half follows the "hips" joint, its upper half the
"head" joint, which has nothing after it, like a real head. The hips carry the move.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

from vgac.glb_compress import build_glb

HEIGHT, HALF = 1.8, 0.2


def column(rows: int = 25, across: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """(points, faces) of a closed box: four walls and two lids, points shared at the edges."""
    index: dict[tuple, int] = {}
    points: list[tuple] = []
    faces: list[tuple] = []

    def vertex(x: float, y: float, z: float) -> int:
        key = (round(x, 6), round(y, 6), round(z, 6))
        if key not in index:
            index[key] = len(points)
            points.append(key)
        return index[key]

    side = np.linspace(-HALF, HALF, across)
    up = np.linspace(0, HEIGHT, rows)

    def sheet(place, first, second):
        for a0, a1 in pairwise(first):
            for b0, b1 in pairwise(second):
                q = [vertex(*place(a, b)) for a, b in ((a0, b0), (a1, b0), (a1, b1), (a0, b1))]
                faces.extend([(q[0], q[1], q[2]), (q[0], q[2], q[3])])

    for s in (-HALF, HALF):
        sheet(lambda a, b, s=s: (a, b, s), side, up)
        sheet(lambda a, b, s=s: (s, b, a), side, up)
    for y in (0.0, HEIGHT):
        sheet(lambda a, b, y=y: (a, y, b), side, side)
    return np.array(points), np.array(faces)


def animated_glb(path: np.ndarray | None = None, fps: float = 30.0, *, animated: bool = True,
                 points: np.ndarray | None = None, faces: np.ndarray | None = None,
                 parts: int = 1, held_pose: bool = False) -> bytes:
    """The column as a GLB. path: (frames, 3) positions of the hips. parts: how many primitives.
    held_pose: add a one-key clip after the move, like the neutral pose beside a humanoid's moves."""
    if points is None:
        points, faces = column()
    if path is None:
        t = np.arange(30) / fps
        path = np.stack([0 * t, 0.05 * np.sin(2 * np.pi * t), 0 * t], axis=1)
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def add(values: np.ndarray, kind: str, component: int, **extra) -> int:
        blob.extend(b"\0" * (-len(blob) % 4))
        data = values.tobytes()
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        accessors.append({"bufferView": len(views) - 1, "componentType": component,
                          "count": len(values), "type": kind, **extra})
        return len(accessors) - 1

    primitives = []
    for chunk in np.array_split(faces, parts):
        used, local = np.unique(chunk, return_inverse=True)
        p = points[used].astype("<f4")
        joints = np.zeros((len(p), 4), np.uint8)
        weights = np.zeros((len(p), 4), "<f4")
        joints[:, 1] = 1
        weights[:, 1] = np.clip((p[:, 1] / HEIGHT - 0.4) / 0.2, 0, 1)
        weights[:, 0] = 1 - weights[:, 1]
        primitives.append({"attributes": {
            "POSITION": add(p, "VEC3", 5126, min=p.min(0).tolist(), max=p.max(0).tolist()),
            "JOINTS_0": add(joints, "VEC4", 5121), "WEIGHTS_0": add(weights, "VEC4", 5126)},
            "indices": add(local.astype("<u4").reshape(-1), "SCALAR", 5125)})
    bind = np.repeat(np.eye(4)[None], 2, axis=0)
    bind[0, 1, 3], bind[1, 1, 3] = -0.2, -0.9
    document = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0, 1]}],
        "nodes": [{"name": "hips", "translation": [0, 0.2, 0], "children": [2]},
                  {"name": "body", "mesh": 0, "skin": 0},
                  {"name": "head", "translation": [0, 0.7, 0]}],
        "meshes": [{"primitives": primitives}],
        "skins": [{"joints": [0, 2],
                   "inverseBindMatrices": add(bind.transpose(0, 2, 1).astype("<f4").reshape(2, 16), "MAT4", 5126)}],
    }
    if animated:
        times = (np.arange(len(path)) / fps).astype("<f4")
        when = add(times, "SCALAR", 5126, min=[float(times[0])], max=[float(times[-1])])
        moved = add((path + [0, 0.2, 0]).astype("<f4"), "VEC3", 5126)
        document["animations"] = [{"name": "move", "samplers": [{"input": when, "output": moved}],
                                   "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]}]
        if held_pose:
            once = add(np.zeros(1, "<f4"), "SCALAR", 5126, min=[0.0], max=[0.0])
            still = add(np.array([[0, 0.2, 0]], "<f4"), "VEC3", 5126)
            document["animations"].append({"name": "neutral_pose", "samplers": [{"input": once, "output": still}],
                                           "channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}]})
    document.update(accessors=accessors, bufferViews=views, buffers=[{"byteLength": len(blob)}])
    return build_glb(document, bytes(blob))
