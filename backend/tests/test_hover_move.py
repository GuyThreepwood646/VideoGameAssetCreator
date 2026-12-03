"""Hover: a whole-object loop for an object that floats. Bob X, Bob Y, Bob Z (up) and Tilt, each with its own slider,
mixed freely, a circle tick and a speed. The description words that set the start values, the values saved on a rig version and re-used,
the clip's keys, the loop check for every motion and mix (the first and last key match, and each motion's period is a
whole fraction of the loop), and the rig stage handing the values to the Blender pass."""

from __future__ import annotations

import asyncio
import json
import math
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.machine_tools import blender as machine_blender
from vgac import declared_parts
from vgac.blender import moving_parts
from vgac.stages import rig

MOTIONS = declared_parts.HOVER_MOTIONS
LOOP = moving_parts.LOOP_FRAMES


def _mix(**values):
    return {**{m: float(values.get(m, 0.0)) for m in MOTIONS}, "circle": bool(values.get("circle", False)),
            "speed": float(values.get("speed", 0.5))}


def _circle(size=0.5, **more):
    return _mix(bob_x=size, bob_y=size, circle=True, **more)


# --- the start values from the description ---------------------------------------------------------------------------

def test_a_floating_description_starts_a_gentle_bob():
    assert declared_parts.default_hover("vehicle", "Hover craft", "a futuristic craft") == {"bob_z": 0.3}
    assert declared_parts.default_hover("prop_rigid", "orb", "a floating magic orb") == {"bob_z": 0.3}
    assert declared_parts.default_hover("prop_articulated", "drone", "") == {"bob_z": 0.3}


def test_a_boat_description_starts_bob_plus_tilt():
    assert declared_parts.default_hover("vehicle", "rowing boat", "") == {"bob_z": 0.3, "tilt": 0.3}


def test_other_descriptions_and_characters_start_with_no_hover():
    assert declared_parts.default_hover("vehicle", "wooden cart", "a plain cart with wheels") is None
    assert declared_parts.default_hover("humanoid", "knight", "a knight who floats on a cloud") is None
    assert declared_parts.default_hover(None, "boat", "") is None
    assert declared_parts.default_hover("vehicle", "boathouse", "a shed") is None


# --- the values: clean, on or off ------------------------------------------------------------------------------------

def test_the_sliders_are_each_zero_to_one_and_missing_ones_are_off():
    assert declared_parts.clean_hover(None) is None
    assert declared_parts.clean_hover({"bob_z": 0.2}) == _mix(bob_z=0.2)
    assert declared_parts.clean_hover(_circle(0.4)) == _circle(0.4)
    for bad in ({"bob_x": -0.1}, {"bob_y": 1.5}, {"tilt": True}, {"bob_z": "high"}, {"circle": 0.5}, {"spin": 0.5},
                {"speed": 1.5}, {"speed": -0.1}):
        with pytest.raises(declared_parts.PartError):
            declared_parts.clean_hover(bad)
    with pytest.raises(declared_parts.PartError):
        declared_parts.clean_hover(0.5)


def test_every_slider_at_zero_is_no_hover():
    assert not declared_parts.hover_on(_mix())
    assert not declared_parts.hover_on(_mix(circle=True))  # a tick alone moves nothing
    assert not declared_parts.hover_on(None)
    assert declared_parts.hover_on(_mix(bob_y=0.1))


# --- stored on the rig version and re-used ---------------------------------------------------------------------------

def test_the_values_are_stored_in_the_parts_file_and_read_back(tmp_path: Path):
    values = _mix(bob_x=0.2, bob_z=0.4, bob_y=0.3, tilt=0.6, circle=True)
    path = declared_parts.write_placed(tmp_path / "parts.json", [], hover=values)
    assert declared_parts.read_hover(path) == values
    assert declared_parts.read_placed(path) == []  # the parts still read as before
    plain = declared_parts.write_placed(tmp_path / "plain.json", [])
    assert declared_parts.read_hover(plain) is None  # no key: no hover set on this version
    assert declared_parts.read_hover(tmp_path / "missing.json") is None


def _stage(parts_file: Path | None, asset_hover):
    return SimpleNamespace(asset=SimpleNamespace(parts=[], category="vehicle", hover=asset_hover),
                           file=lambda name: str(parts_file) if parts_file else None, parent=None)


def test_the_rig_uses_the_values_saved_on_the_version_over_the_setup_values(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rig, "stiff_parts_path", lambda sc: Path(sc.file("parts")) if sc.file("parts") else None)
    saved = declared_parts.write_placed(tmp_path / "parts.json", [], hover=_mix(bob_x=0.2))
    assert rig.hover_for(_stage(saved, {"bob_z": 0.9})) == _mix(bob_x=0.2)  # the person's later sliders win
    assert rig.hover_for(_stage(None, {"bob_z": 0.9})) == _mix(bob_z=0.9)  # a first rig starts from the setup values
    assert rig.hover_for(_stage(None, None)) == _mix()  # no hover


# --- the clip: keys, periods and the loop -----------------------------------------------------------------------------

def _keys(values):
    return moving_parts.hover_keys(values, 2.0)


def _row(key):
    frame, loc, rot = key
    return (frame,) + tuple(loc) + tuple(rot)


def _exported(values):
    """Each key's place in the exported file's axes (x side to side, y up, z forward and back)."""
    return [moving_parts.blender_to_gltf(loc) for _, loc, _ in _keys(values)]


def _assert_loops(values):
    keys = _keys(values)
    assert keys[0][0] == 0 and keys[-1][0] == LOOP
    first, last = _row(keys[0])[1:], _row(keys[-1])[1:]
    assert all(abs(a - b) < 1e-9 for a, b in zip(first, last)), (values, first, last)


@pytest.mark.parametrize("motion", MOTIONS)
def test_each_motion_alone_loops_without_a_jump(motion):
    _assert_loops(_mix(**{motion: 0.5}))


@pytest.mark.parametrize("values", [
    _mix(bob_z=0.3, tilt=0.3),  # a boat
    _circle(0.4, bob_z=0.3),  # a drone
    _mix(bob_x=1.0, bob_z=1.0, bob_y=1.0, tilt=1.0, circle=True),  # everything at once
    _mix(bob_x=0.7, bob_y=0.2, tilt=0.9),
])
def test_any_mix_loops_without_a_jump(values):
    _assert_loops(values)


@pytest.mark.parametrize("motion", MOTIONS)
@pytest.mark.parametrize("circle", [False, True])
def test_each_period_is_a_whole_fraction_of_the_loop(motion, circle):
    period = moving_parts.hover_period(motion, circle)
    assert LOOP % period == 0, (motion, period)  # whole cycles in the loop, so the mix repeats at the loop's end


@pytest.mark.parametrize("motion, axis", [("bob_x", 0), ("bob_z", 1), ("bob_y", 2)])  # z is up: the file's y
def test_each_bob_moves_the_object_only_along_its_own_axis(motion, axis):
    places = _exported(_mix(**{motion: 0.8}))
    reach = [max(p[i] for p in places) - min(p[i] for p in places) for i in range(3)]
    assert [r > 1e-9 for r in reach] == [i == axis for i in range(3)], (motion, reach)
    full = 0.8 * moving_parts.BOB_REACH * 2.0
    # up and down rises from rest by the full reach; the level bobs go that far to each side of rest
    assert math.isclose(reach[axis], full if motion == "bob_z" else 2 * full, rel_tol=0.02)  # keys every 2 frames can miss the very top
    assert all(rot == (0.0, 0.0) for _, _, rot in _keys(_mix(**{motion: 0.8})))  # no lean without tilt


def test_tilt_rocks_in_place():
    keys = _keys(_mix(tilt=0.5))
    assert all(loc == (0.0, 0.0, 0.0) for _, loc, _ in keys)
    assert max(abs(r[0]) for _, _, r in keys) > 0 and max(abs(r[1]) for _, _, r in keys) > 0
    assert _keys(_mix())[0][1:] == ((0.0, 0.0, 0.0), (0.0, 0.0))


def test_a_circle_goes_round_once_a_loop_from_the_rest_place():
    radius = 0.5 * moving_parts.BOB_REACH * 2.0
    places = _exported(_circle(0.5))
    assert all(abs(c) < 1e-12 for c in places[0])
    for x, y, z in places:
        assert abs(y) < 1e-12 and math.isclose(math.hypot(x + radius, z), radius, rel_tol=1e-9)
    assert math.isclose(min(p[0] for p in places), -2 * radius, rel_tol=0.01)  # once round: the far side is reached
    assert moving_parts.hover_clip_lengths(_circle())["periods"] == {"bob_x": LOOP, "bob_y": LOOP}


def test_a_circle_needs_both_level_bobs():
    for motion in ("bob_x", "bob_y"):
        assert _keys(_mix(**{motion: 0.5}, circle=True)) == _keys(_mix(**{motion: 0.5}))
    together = _exported(_mix(bob_x=0.5, bob_y=0.5))  # without the tick they move in step: a straight line
    assert all(math.isclose(abs(x), abs(z), abs_tol=1e-12) for x, _, z in together)


def test_tilt_leans_the_way_the_object_travels():
    # In Blender's terms a positive turn about y leans the top toward +x; a negative turn about x leans it toward +y.
    frame, loc, rot = _keys(_mix(bob_x=0.5, tilt=0.5))[0]
    assert frame == 0 and rot[1] > 0 and abs(rot[0]) < 1e-12
    later = next(k for k in _keys(_mix(bob_x=0.5, tilt=0.5)) if k[0] == 14)  # on the way back: the lean reverses
    assert later[2][1] < 0
    frame, loc, rot = _keys(_mix(bob_y=0.5, tilt=0.5))[0]
    assert rot[0] < 0 and abs(rot[1]) < 1e-12
    frame, loc, rot = _keys(_circle(tilt=0.5))[0]  # a circle sets off along +y
    assert rot[0] < 0 and abs(rot[1]) < 1e-12


def test_speed_sets_the_loop_length_and_the_middle_is_the_old_two_seconds():
    assert declared_parts.clean_hover({"bob_z": 0.2})["speed"] == 0.5  # missing speed is the middle
    assert declared_parts.clean_hover({"bob_z": 0.2, "speed": 0.0})["speed"] == 0.0
    assert not declared_parts.hover_on(_mix(speed=1.0))  # speed alone moves nothing
    lengths = [moving_parts.hover_loop_frames(s / 10) for s in range(11)]
    assert lengths[0] == 2 * LOOP and lengths[5] == LOOP and abs(lengths[10] - LOOP / 2) <= 2
    assert lengths == sorted(lengths, reverse=True) and len(set(lengths)) == len(lengths)  # faster is always shorter
    assert moving_parts.hover_clip_lengths(_mix(bob_z=0.5))["frames"] == LOOP


@pytest.mark.parametrize("speed", [0.0, 0.15, 0.37, 0.5, 0.8, 1.0])
@pytest.mark.parametrize("values", [_mix(bob_z=0.5), _mix(bob_y=0.5, tilt=0.3), _circle(0.4, bob_z=0.3, tilt=0.5)])
def test_every_speed_loops_without_a_jump_and_keeps_its_reach(speed, values):
    timed = {**values, "speed": speed}
    loop = moving_parts.hover_loop_frames(speed)
    keys = _keys(timed)
    assert keys[0][0] == 0 and keys[-1][0] == loop
    assert all(abs(a - b) < 1e-9 for a, b in zip(_row(keys[0])[1:], _row(keys[-1])[1:]))
    for period in moving_parts.hover_clip_lengths(timed)["periods"].values():
        assert loop % period == 0
    reach = lambda ks: max(abs(c) for k in ks for c in k[1])  # noqa: E731
    assert math.isclose(reach(keys), reach(_keys(values)), rel_tol=0.05)  # speed changes timing, not size


def test_z_is_up_in_blender_and_y_is_up_in_the_file():
    up = _keys(_mix(bob_z=0.8))
    assert max(k[1][2] for k in up) > 0 and all(k[1][0] == 0 and k[1][1] == 0 for k in up)
    assert all(p[0] == 0 and p[2] == 0 for p in _exported(_mix(bob_z=0.8)))


def test_a_low_setting_moves_less_than_a_high_one():
    low = max(abs(k[1][2]) for k in _keys(_mix(bob_z=0.2)))
    high = max(abs(k[1][2]) for k in _keys(_mix(bob_z=0.9)))
    assert 0 < low < high


def test_the_rig_pass_gets_the_values_only_when_one_is_on(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    monkeypatch.setattr(rig, "hover_for", lambda sc: _mix(bob_z=0.4, bob_x=0.1))
    seen = {}

    async def blender(script, args, **kwargs):
        seen["args"] = list(args)
        Path(args[1]).write_bytes(b"g")
        Path(args[2]).write_bytes(b"g")
        Path(args[args.index("--report") + 1]).write_text(json.dumps({
            "ok": True, "fps": 30, "parts": [], "clips": [{"name": "hover", "loop": True}]}), encoding="utf-8")

    sc = SimpleNamespace(asset=SimpleNamespace(parts=[], category="vehicle"), set_params=lambda **k: seen.setdefault("params", k),
                         set_metrics=lambda **k: None, progress=lambda *a, **k: None, dir=tmp_path, register=lambda *a, **k: None,
                         settings=SimpleNamespace(blender_timeout_seconds=1), blender=blender)
    checks = asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb"))
    assert checks == []  # nothing declared to check: a hover-only object has no part to check
    assert json.loads(seen["args"][seen["args"].index("--hover") + 1]) == _mix(bob_z=0.4, bob_x=0.1)
    assert seen["params"][rig.HOVER_PARAM] == _mix(bob_z=0.4, bob_x=0.1)


@pytest.mark.parametrize("values", [
    _mix(bob_z=1.0), _mix(bob_z=0.3, tilt=0.3), _circle(bob_z=0.5), _mix(bob_x=1.0, bob_z=1.0, bob_y=1.0, tilt=1.0),
])
def test_no_frame_goes_below_rest(values):
    """A model standing on the ground must never sink into it: the vertical motion starts at rest and only rises."""
    for frame, loc, rot in _keys(values):
        assert loc[2] >= -1e-12, (frame, loc)


def test_no_values_means_no_clip_and_no_argument(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    monkeypatch.setattr(rig, "hover_for", lambda sc: dict(declared_parts.HOVER_OFF))
    seen = {}

    async def blender(script, args, **kwargs):
        seen["args"] = list(args)
        raise AssertionError("no pass should run for no hover and no parts")

    sc = SimpleNamespace(asset=SimpleNamespace(parts=[], category="vehicle"), set_params=lambda **k: seen.setdefault("params", k),
                         set_metrics=lambda **k: None, progress=lambda *a, **k: None, dir=tmp_path, register=lambda *a, **k: None,
                         settings=SimpleNamespace(blender_timeout_seconds=1), blender=blender)
    assert asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb")) is None
    assert "args" not in seen


def test_part_moves_and_hover_go_to_the_pass_together(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [{"name": "propeller", "kind": "spin", "locations": [[0, 0, 0]]}])
    monkeypatch.setattr(rig, "hover_for", lambda sc: _mix(bob_z=0.5))
    seen = {}

    async def blender(script, args, **kwargs):
        seen["args"] = list(args)
        Path(args[1]).write_bytes(b"g")
        Path(args[2]).write_bytes(b"g")
        Path(args[args.index("--report") + 1]).write_text(json.dumps({"ok": True, "fps": 30, "parts": [{"name": "propeller"}],
                                                                       "clips": []}), encoding="utf-8")

    sc = SimpleNamespace(asset=SimpleNamespace(parts=[{"name": "propeller", "kind": "spin"}], category="vehicle"),
                         set_params=lambda **k: None, set_metrics=lambda **k: None, progress=lambda *a, **k: None, dir=tmp_path,
                         register=lambda *a, **k: None, settings=SimpleNamespace(blender_timeout_seconds=1), blender=blender)
    asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb"))
    assert "--parts" in seen["args"] and "--hover" in seen["args"]
    assert math.isclose(json.loads(seen["args"][seen["args"].index("--hover") + 1])["bob_z"], 0.5)


# --- the Blender pass itself: hover with nothing to cut ----------------------------------------------------------------

BLENDER = machine_blender() or Path("blender-not-found")
# a cube with one face off, so a cap added to a model that nothing was cut from would show
OPEN_CUBE = """import sys, bmesh, bpy
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.mesh.primitive_cube_add(size=2)
bm = bmesh.new()
bm.from_mesh(bpy.context.object.data)
bm.faces.ensure_lookup_table()
bmesh.ops.delete(bm, geom=[bm.faces[0]], context="FACES_ONLY")
bm.to_mesh(bpy.context.object.data)
bpy.ops.export_scene.gltf(filepath=sys.argv[-1], export_format="GLB")
"""


def _glb(path: Path):
    data = path.read_bytes()
    return json.loads(data[20:20 + struct.unpack_from("<I", data, 12)[0]])


def _triangles(doc):
    return sum(doc["accessors"][p["indices"]]["count"] // 3 for m in doc["meshes"] for p in m["primitives"])


def _blender(*args):
    done = subprocess.run([str(BLENDER), "-b", "--factory-startup", "--python-exit-code", "1", "--python", *map(str, args)],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]


@pytest.mark.skipif(not BLENDER.is_file(), reason="needs Blender (VGAC_TEST_BLENDER)")
@pytest.mark.parametrize("parts", [
    [],  # nothing declared to move
    [{"name": "wheel", "kind": "spin", "locations": []}],  # a declared part the shape search does not find
], ids=["no-parts", "part-not-found"])
def test_the_pass_makes_the_hover_clip_when_nothing_is_cut(tmp_path: Path, parts):
    make = tmp_path / "make.py"
    make.write_text(OPEN_CUBE, encoding="utf-8")
    cube, rig_glb, anim_glb = tmp_path / "cube.glb", tmp_path / "rig.glb", tmp_path / "anim.glb"
    _blender(make, "--", cube)
    (tmp_path / "parts.json").write_text(json.dumps({"parts": parts}), encoding="utf-8")
    _blender(Path(moving_parts.__file__), "--", cube, rig_glb, anim_glb, "--parts", tmp_path / "parts.json",
             "--report", tmp_path / "report.json", "--hover", json.dumps(_mix(bob_z=1.0)))
    report = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert report["ok"] and report["parts"] == [] and [c["name"] for c in report["clips"]] == ["hover"], report
    assert [a["name"] for a in _glb(anim_glb)["animations"]] == ["hover"]
    assert _triangles(_glb(rig_glb)) == _triangles(_glb(cube))  # nothing cut, so nothing capped

