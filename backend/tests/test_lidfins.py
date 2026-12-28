"""Fins round the eyes replaced by a smooth lid patch (blender/lidfins.py), on a synthetic face."""
from __future__ import annotations

import json
import math
import subprocess

import numpy as np
import machine_tools
import pytest
from PIL import Image

from vgac.blender import lidfins as mesh_work

STEP, HALF, FIN = 0.0025, 0.08, 0.015
EYES = (-0.032, 0.032)
HALF_U, HALF_V = 0.022, 0.015


def surface(x, y):
    return math.sqrt(0.1 ** 2 - x * x * 0.5 - y * y * 0.5)


def face_with_fins(path):
    """A curved face with a raised ring round each eye, and a lock of hair hanging past the outer side of one."""
    import trimesh

    n = int(round(2 * HALF / STEP)) + 1
    at = np.linspace(-HALF, HALF, n)
    verts = []
    for y in at:
        for x in at:
            r = min(math.hypot((x - u) / HALF_U, y / HALF_V) for u in EYES)
            verts.append([x, y, surface(x, y) + (FIN if 0.45 < r < 0.7 else 0.0)])
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces += [[a, a + 1, a + n + 1], [a, a + n + 1, a + n]]
    head = len(verts)
    ys = np.linspace(-0.05, 0.06, 45)
    for y in ys:
        verts += [[x, y, surface(x, y) + 0.012] for x in (-0.06, -0.04)]
    for k in range(len(ys) - 1):
        a = head + 2 * k
        faces += [[a, a + 1, a + 3], [a, a + 3, a + 2]]
    v = np.array(verts)
    uv = np.clip((v[:, :2] + HALF) / (2 * HALF) * 0.6 + 0.02, 0, 1)
    material = trimesh.visual.material.PBRMaterial(baseColorTexture=Image.new("RGB", (64, 64), (180, 140, 120)))
    trimesh.Trimesh(v, np.array(faces), process=False,
                    visual=trimesh.visual.TextureVisuals(uv=uv, material=material)).export(path)


def test_the_fins_go_and_a_lock_across_an_eye_is_eased_aside(tmp_path):
    exe = machine_tools.blender()
    if exe is None:
        pytest.skip("Blender not found")
    import trimesh

    src, dst = tmp_path / "head.glb", tmp_path / "out.glb"
    face_with_fins(src)
    job = {"camera": {"target": [0.0, 0.0, 0.1], "right": [1, 0, 0], "up": [0, 1, 0], "forward": [0, 0, -1]},
           "eyes": [{"centre": [u, 0.0], "half_u": HALF_U, "half_v": HALF_V, "reach": 1.3 * HALF_U,
                     "lid": 0.1 - surface(u, 0.0), "rect": [0.7 + 0.1 * i, 0.7, 0.08]} for i, u in enumerate(EYES)]}
    (tmp_path / "job.json").write_text(json.dumps(job), encoding="utf-8")
    run = subprocess.run([str(exe), "-b", "--python-exit-code", "1", "--python", mesh_work.__file__, "--", str(src), str(dst),
                          "--job", str(tmp_path / "job.json"), "--report", str(tmp_path / "report.json")],
                         capture_output=True, text=True, timeout=600)
    assert run.returncode == 0, run.stdout[-2000:] + run.stderr[-2000:]
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["ok"], report
    assert report["open_edges_after"] <= report["open_edges_before"]

    out = trimesh.load(dst, force="mesh", process=False)
    stands = out.vertices[:, 2] - np.array([surface(x, y) for x, y in out.vertices[:, :2]])
    lock = stands > 0.009
    for u in EYES:
        opening = np.hypot((out.vertices[:, 0] - u) / (0.5 * HALF_U), out.vertices[:, 1] / (0.5 * HALF_V)) < 1
        assert opening.any() and stands[opening].max() < 0.003  # nothing stands in or round the opening
    assert lock.any() and out.vertices[lock, 1].max() > 0.055 and out.vertices[lock, 1].min() < -0.045  # the lock is kept
