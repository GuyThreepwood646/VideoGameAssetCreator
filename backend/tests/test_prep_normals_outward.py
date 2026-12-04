"""The clean-up never hands on a closed piece turned inside out (blender/prep.py normals_outward).

Blender's "recalculate outside" reads the way out from the surface point farthest from the middle. On a thin double-walled
piece that point can belong to the inner wall, and then the whole piece comes out facing inward."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from test_great_assets_laneb import BACKEND, _blender


def _double_wall(spike: bool):
    """A closed double-walled ball (walls 1 mm apart on a 1 m ball) joined through one opening, facing outward; with
    `spike`, one point of the inner wall pokes out past the outer one."""
    trimesh = pytest.importorskip("trimesh")
    ball = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
    v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
    n = len(v)
    inner = v * 0.998
    a, b, c = f[0]
    if spike:
        far = int(np.argmin(v @ v[a]))  # on the side away from the opening
        inner[far] = v[far] * 1.08
    faces = list(f[1:]) + [tri[::-1] + n for tri in f[1:]]
    for p, q in ((a, b), (b, c), (c, a)):
        faces += [(p, q, q + n), (p, q + n, p + n)]
    return trimesh.Trimesh(np.concatenate([v, inner]), np.array(faces), process=False)


def _prep(tmp_path, mesh, name):
    exe = _blender()
    if not exe:
        pytest.skip("Blender not installed")
    trimesh = pytest.importorskip("trimesh")
    src, out = tmp_path / f"{name}.glb", tmp_path / f"{name}_prep.glb"
    mesh.export(src)
    subprocess.run([exe, "-b", "--factory-startup", "--python", str(BACKEND / "vgac" / "blender" / "prep.py"), "--", str(src),
                    str(out), "box", "--budget", "100000", "--pivot", "center"], check=True, capture_output=True, timeout=300)
    done = trimesh.load(out, force="mesh", process=False)
    t = np.asarray(done.vertices)[np.asarray(done.faces)]
    t = t - t.reshape(-1, 3).mean(axis=0)
    volume = float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6)
    return volume, json.loads((tmp_path / f"{name}_prep_report.json").read_text())


def test_a_thin_double_wall_that_blender_would_turn_inside_out_stays_facing_outward(tmp_path):
    mesh = _double_wall(spike=True)
    assert mesh.is_winding_consistent and mesh.volume > 0
    volume, report = _prep(tmp_path, mesh, "spiked")
    assert volume > 0
    assert report["normals_turned_back"] == 1


def test_pieces_blender_faces_outward_are_left_alone(tmp_path):
    for name, mesh in (("wall", _double_wall(spike=False)), ("ball", pytest.importorskip("trimesh").creation.icosphere(3, 0.5))):
        volume, report = _prep(tmp_path, mesh, name)
        assert volume > 0
        assert report["normals_turned_back"] == 0
