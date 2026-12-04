"""A hinged lid made hollow (blender/hollow.py, vgac/innerpaint.py): where it opens, the inside's outline, the texture
square, the painted colours, and the whole pass in Blender on a synthetic box (skipped without Blender)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from tests.machine_tools import blender

BLENDER_DIR = Path(__file__).resolve().parents[1] / "vgac" / "blender"
sys.path.insert(0, str(BLENDER_DIR))
import hollow  # noqa: E402
import moving_parts as mp  # noqa: E402

from vgac import innerpaint  # noqa: E402
from tests.test_moving_parts import voxels  # noqa: E402


def box_cells(groove: bool = True, gaps: bool = False):
    """A 10 x 8 box, 8 cells tall; with a groove all round the layer at height 4. gaps: bands cross the groove."""
    cells = [(i, j, k) for i in range(10) for j in range(8) for k in range(8)]
    if groove:
        def rim(i, j):
            return i in (0, 9) or j in (0, 7)

        def band(i, j):
            return gaps and i in (2, 7)
        cells = [c for c in cells if not (c[2] == 4 and rim(c[0], c[1]) and not band(c[0], c[1]))]
    return voxels(cells)


def welded(co, faces):
    inv, wco = mp.weld(co)
    return wco, inv[faces]


def test_the_seam_is_the_groove_all_round():
    z, how = hollow.seam_height(*welded(*box_cells()))
    assert 0.39 <= z <= 0.51 and how == "a groove all round"


def test_bands_across_the_lid_still_leave_a_groove_most_of_the_way_round():
    z, how = hollow.seam_height(*welded(*box_cells(gaps=True)))
    assert 0.39 <= z <= 0.51 and how.startswith("a groove")


def test_a_plain_box_has_no_seam_and_a_level_weld_ring_gives_one():
    co, faces = welded(*box_cells(groove=False))
    assert hollow.seam_height(co, faces) is None
    assert hollow.seam_height(co, faces, (0.5, 0.8)) == (0.5, "the level of the lid's edge")
    assert hollow.seam_height(co, faces, (0.5, 0.1)) is None


def test_lid_names():
    assert hollow.lid_names("lid") and hollow.lid_names("Lid 2")
    assert not hollow.lid_names("door") and not hollow.lid_names("hatch")


def square(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float)


def test_the_inside_keeps_one_wall_from_the_cut_and_leaves_out_a_latch():
    wall = 0.04
    latch = np.array([[0, 0], [0.45, 0], [0.45, -0.05], [0.5, -0.05], [0.5, 0], [1, 0], [1, 0.8], [0, 0.8]], dtype=float)
    hole = square(0.2, 0.01, 0.23, 0.02)[::-1]
    out = hollow.inner_outline([latch, hole], wall)
    assert out is not None and hollow.area2(out) > 0
    assert hollow.distance_to(hollow.densify(out, 0.01), [latch, hole]).min() >= 0.55 * wall
    assert out[:, 1].min() > 0  # the latch is narrower than two walls
    assert 0.55 < hollow.area2(out) < 0.8 * 1.0
    assert hollow.inner_outline([square(0, 0, 0.06, 1.0)], wall) is None


def test_holes_in_a_section_are_outside_it():
    loops = [square(0, 0, 1, 1), square(0.4, 0.4, 0.6, 0.6)]
    assert hollow.points_inside([[0.1, 0.1], [0.5, 0.5], [1.5, 0.5]], loops).tolist() == [True, False, False]


def test_a_cut_must_be_as_wide_as_the_object():
    assert hollow.section_fits([square(0, 0, 1, 0.8)], (0, 0), (1, 0.8))
    assert not hollow.section_fits([square(0.1, 0.1, 0.5, 0.4)], (0, 0), (1, 0.8))


def test_the_triangle_target_comes_from_the_look_and_platform():
    from types import SimpleNamespace

    from vgac.stages import rig

    def aim(look):
        return rig._triangle_aim(SimpleNamespace(platform="pc_mid", asset=SimpleNamespace(style_preset=look, category="prop_articulated")))

    assert aim("retro64") <= hollow.LEAN_BUDGET and aim("lowpoly_flat") <= hollow.LEAN_BUDGET < aim("painted")


def test_a_ring_shaped_cut_means_the_model_already_has_an_inside():
    assert hollow.already_hollow([square(0, 0, 1, 1), square(0.05, 0.05, 0.95, 0.95)])
    assert not hollow.already_hollow([square(0, 0, 1, 1), square(0.4, 0.4, 0.45, 0.45)])


def test_the_free_square_avoids_what_is_taken():
    taken = np.zeros((32, 32), dtype=bool)
    taken[:, :20] = True
    x, y, side = hollow.largest_square(taken)
    assert side == 12 and x == 20 and not taken[y:y + side, x:x + side].any()
    assert hollow.largest_square(np.ones((8, 8), dtype=bool))[2] == 0


def test_cells_map_into_the_square_and_meet_their_neighbours():
    tile, sq = 0.5, (0.1, 0.2, 0.05)
    left = hollow.cell_uv([[0.0, 0.0, 1], [0.5, 0.0, 1], [0.5, 0.5, 1]], (0, 0, 1), tile, sq)
    right = hollow.cell_uv([[0.5, 0.0, 1], [1.0, 0.0, 1], [0.5, 0.5, 1]], (0, 0, 1), tile, sq)
    for uv in (left, right):
        assert (uv >= np.array([0.1, 0.2]) - 1e-9).all() and (uv <= np.array([0.15, 0.25]) + 1e-9).all()
    assert np.allclose(left[1], right[0])  # mirrored: the shared corner takes the same texel


def test_the_inside_takes_the_walls_own_colour_and_boards_only_for_wood(tmp_path):
    base = np.zeros((256, 256, 3), dtype=np.uint8)
    base[:, :180] = (200, 80, 60)  # red walls
    base[:, 180:] = (240, 220, 120)  # yellow bands
    Image.fromarray(base).save(tmp_path / "base.png")
    Image.fromarray(np.zeros((256, 256), dtype=np.uint8)).save(tmp_path / "metal.png")
    Image.fromarray(np.full((256, 256), 40, dtype=np.uint8)).save(tmp_path / "rough.png")
    rng = np.random.default_rng(1)
    samples = np.c_[rng.random(400), rng.random(400) * 0.5].tolist()
    plan = {"samples": samples, "inner_square": [0.05, 0.6, 0.2], "rim_square": [0.4, 0.6, 0.2]}
    maps = {"base_color": tmp_path / "base.png", "metallic": tmp_path / "metal.png", "roughness": tmp_path / "rough.png"}
    out = innerpaint.paint(plan, maps, tmp_path)
    got = np.asarray(Image.open(out["base_color"]))
    inner = got[int(256 * (1 - 0.7)), int(256 * 0.15)].astype(float)
    assert inner[0] > 2 * inner[2] and inner[1] < 0.6 * inner[0]  # red, not the bands' yellow
    assert int(np.asarray(Image.open(out["roughness"]))[int(256 * 0.3), int(256 * 0.15)]) >= innerpaint.SHINE_FLOOR
    assert (got[150:] == base[150:]).all()  # nothing outside the two squares changes
    assert innerpaint.has_boards("painted", "Chest a wooden chest") and not innerpaint.has_boards("clay", "a wooden chest")
    assert not innerpaint.has_boards("painted", "a steel locker")


# ------------------------------------------------------------------------------------------------------------- Blender
MAKE = r'''
import bpy, sys, json
argv = sys.argv[sys.argv.index("--") + 1:]
mesh, out = json.load(open(argv[0])), argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
me = bpy.data.meshes.new("box"); me.from_pydata(mesh["co"], [], mesh["faces"]); me.update()
uv = me.uv_layers.new(name="UVMap")
n = len(me.polygons); side = int(n ** 0.5) + 1
for p in me.polygons:
    x, y = (p.index % side) * 0.6 / side, (p.index // side) * 0.9 / side
    for li, c in zip(p.loop_indices, ((0, 0), (1, 0), (0, 1))):
        uv.data[li].uv = (x + c[0] * 0.5 / side, y + c[1] * 0.5 / side)
ob = bpy.data.objects.new("box", me); bpy.context.scene.collection.objects.link(ob)
bpy.ops.export_scene.gltf(filepath=out, export_format="GLB")
'''


def run_pass(tmp_path, exe, name, part, hollow_flag=True, budget=None):
    co, faces = box_cells()
    (tmp_path / "mesh.json").write_text(json.dumps({"co": co.tolist(), "faces": faces.tolist()}))
    (tmp_path / "make.py").write_text(MAKE)
    glb = tmp_path / "box.glb"
    subprocess.run([exe, "-b", "--python-exit-code", "1", "--python", str(tmp_path / "make.py"), "--",
                    str(tmp_path / "mesh.json"), str(glb)], check=True, capture_output=True)
    parts = tmp_path / f"{name}.parts.json"
    parts.write_text(json.dumps({"parts": [{"name": part, "kind": "hinge", "locations": [], "side": "auto",
                                            "open_at_rest": False, "angle": 100.0}]}))
    report = tmp_path / f"{name}.json"
    cmd = [exe, "-b", "--python-exit-code", "1", "--python", str(BLENDER_DIR / "moving_parts.py"), "--", str(glb),
           str(tmp_path / f"{name}.glb"), str(tmp_path / f"{name}_anim.glb"), "--parts", str(parts), "--report", str(report)]
    extra = (["--hollow"] if hollow_flag else []) + (["--budget", str(budget)] if budget else [])
    subprocess.run(cmd + extra, check=True, capture_output=True)
    return json.loads(report.read_text())


def test_in_blender_a_lid_is_cut_level_and_both_halves_are_hollow(tmp_path):
    exe = blender()
    if not exe:
        pytest.skip("no Blender")
    rep = run_pass(tmp_path, str(exe), "lid", "lid")
    assert rep["ok"], rep
    h = rep["hollow"]
    assert 0.39 <= h["seam_m"] <= 0.51 and h["depth_m"] > 0.2 and h["lid_depth_m"] > 0.1
    assert rep["added_open_edges"] == 0 and rep["rest_offset_m"] < 1e-4 and h["samples"]
    assert rep["parts"][0]["how"] == "back edge" and rep["parts"][0]["inside_open"] < 0.2
    # a small triangle budget gets the same inside in fewer faces
    small = run_pass(tmp_path, str(exe), "small", "lid", budget=hollow.LEAN_BUDGET)
    assert small["hollow"]["lean"] and not h["lean"] and small["added_open_edges"] == 0
    faces = [sum(m["faces"] for m in r["meshes"].values()) for r in (small, rep)]
    assert faces[0] < faces[1]
    # without the flag, or for a part that is no lid, the cut is the plain one
    assert "hollow" not in run_pass(tmp_path, str(exe), "plain", "lid", hollow_flag=False)
    assert "hollow" not in run_pass(tmp_path, str(exe), "door", "door")
