"""Small holes that show a building's inside are warned about (blender/seeinto.py, meshgeom.see_through_check)."""

from __future__ import annotations

import json
import subprocess

import numpy as np
import pytest

from test_great_assets_laneb import BACKEND, _blender

from vgac import fixnotes, guidance, meshgeom


def test_the_limit_sits_between_a_whole_building_and_a_faint_hollow_wall():
    assert meshgeom.see_through_check("environment", {"see_into": 0.00029})["ok"]
    faint = meshgeom.see_through_check("environment", {"see_into": 0.00047})
    assert not faint["ok"] and faint["value"] == 0.00047


def test_the_check_warns_over_the_limit_on_buildings_only():
    holed = meshgeom.summary("environment", {"edges": 30, "see_into": 0.005})
    bad = meshgeom.see_through_check("environment", holed)
    assert bad["id"] == "see_through" and bad["severity"] == "warn" and not bad["ok"]
    assert meshgeom.see_through_check("environment", {"see_into": 0.0003})["ok"]
    assert meshgeom.see_through_check("environment", meshgeom.summary("environment", {"edges": 30})) is None  # not measured
    assert meshgeom.see_through_check("humanoid", {"see_into": 0.02}) is None
    assert "see_through" in guidance.CHECK_GUIDE and "see_through" in fixnotes.EXTRA_FIXES


def _holed_shell(holes: int):
    """A hollow ball with 2 mm walls and `holes` openings through both walls, each one triangle wide."""
    trimesh = pytest.importorskip("trimesh")
    ball = trimesh.creation.icosphere(subdivisions=4, radius=0.5)
    v, f = np.asarray(ball.vertices), np.asarray(ball.faces)
    n = len(v)
    picked, used = [], set()
    for i in np.random.default_rng(0).permutation(len(f)):
        if len(picked) < holes and not used & set(f[i]):
            picked.append(int(i))
            used |= set(f[i])
    keep = np.setdiff1d(np.arange(len(f)), picked)
    faces = list(f[keep]) + [tri[::-1] + n for tri in f[keep]]
    for i in picked:
        a, b, c = f[i]
        for p, q in ((a, b), (b, c), (c, a)):
            faces += [(p, q, q + n), (p, q + n, p + n)]
    return trimesh.Trimesh(np.concatenate([v, v * 0.996]), np.array(faces), process=False)


def _see_into(tmp_path, mesh, name):
    exe = _blender()
    if not exe:
        pytest.skip("Blender not installed")
    src = tmp_path / f"{name}.glb"
    mesh.export(src)
    subprocess.run([exe, "-b", "--factory-startup", "--python", str(BACKEND / "vgac" / "blender" / "mesh_health.py"), "--", str(src),
                    str(tmp_path / name), "64", "--see-into"], check=True, capture_output=True, timeout=300)
    return json.loads((tmp_path / name / "health.json").read_text())["see_into"]


def test_blender_a_holed_hollow_shell_is_over_the_limit_and_a_whole_one_is_not(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    assert _see_into(tmp_path, _holed_shell(60), "holed") > 3 * meshgeom.SEE_INTO_MAX
    assert _see_into(tmp_path, _holed_shell(0), "shell") < meshgeom.SEE_INTO_MAX / 3
    assert _see_into(tmp_path, trimesh.creation.box((1.0, 0.6, 0.8)), "box") < meshgeom.SEE_INTO_MAX / 3
