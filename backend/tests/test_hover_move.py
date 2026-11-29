"""Hover: a whole-object loop for an object that floats. Four motions (bob, sway, tilt, circle), each with its own
slider, mixed freely. The description words that set the start values, the values saved on a rig version and re-used,
the clip's keys, the loop check for every motion and mix (the first and last key match, and each motion's period is a
whole fraction of the loop), and the rig stage handing the values to the Blender pass."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from vgac import declared_parts
from vgac.blender import moving_parts
from vgac.stages import rig

MOTIONS = declared_parts.HOVER_MOTIONS
LOOP = moving_parts.LOOP_FRAMES


def _mix(**values):
    return {m: float(values.get(m, 0.0)) for m in MOTIONS}


# --- the start values from the description ---------------------------------------------------------------------------

def test_a_floating_description_starts_a_gentle_bob():
    assert declared_parts.default_hover("vehicle", "Hover craft", "a futuristic craft") == {"bob": 0.3}
    assert declared_parts.default_hover("prop_rigid", "orb", "a floating magic orb") == {"bob": 0.3}
    assert declared_parts.default_hover("prop_articulated", "drone", "") == {"bob": 0.3}


def test_a_boat_description_starts_bob_plus_tilt():
    assert declared_parts.default_hover("vehicle", "rowing boat", "") == {"bob": 0.3, "tilt": 0.3}


def test_other_descriptions_and_characters_start_with_no_hover():
    assert declared_parts.default_hover("vehicle", "wooden cart", "a plain cart with wheels") is None
    assert declared_parts.default_hover("humanoid", "knight", "a knight who floats on a cloud") is None
    assert declared_parts.default_hover(None, "boat", "") is None
    assert declared_parts.default_hover("vehicle", "boathouse", "a shed") is None


# --- the values: clean, on or off ------------------------------------------------------------------------------------

def test_the_four_values_are_each_zero_to_one_and_missing_ones_are_zero():
    assert declared_parts.clean_hover(None) is None
    assert declared_parts.clean_hover({"bob": 0.2}) == _mix(bob=0.2)
    for bad in ({"bob": -0.1}, {"sway": 1.5}, {"tilt": True}, {"bob": "high"}, {"spin": 0.5}):
        with pytest.raises(declared_parts.PartError):
            declared_parts.clean_hover(bad)
    with pytest.raises(declared_parts.PartError):
        declared_parts.clean_hover(0.5)  # the old single slider is not a value any more


def test_all_four_at_zero_is_no_hover():
    assert not declared_parts.hover_on(_mix())
    assert not declared_parts.hover_on(None)
    assert declared_parts.hover_on(_mix(circle=0.1))


# --- stored on the rig version and re-used ---------------------------------------------------------------------------

def test_the_values_are_stored_in_the_parts_file_and_read_back(tmp_path: Path):
    values = _mix(bob=0.4, sway=0.2, tilt=0.6, circle=0.0)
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
    saved = declared_parts.write_placed(tmp_path / "parts.json", [], hover=_mix(sway=0.2))
    assert rig.hover_for(_stage(saved, {"bob": 0.9})) == _mix(sway=0.2)  # the person's later sliders win
    assert rig.hover_for(_stage(None, {"bob": 0.9})) == _mix(bob=0.9)  # a first rig starts from the setup values
    assert rig.hover_for(_stage(None, None)) == _mix()  # no hover


# --- the clip: keys, periods and the loop -----------------------------------------------------------------------------

def _keys(values):
    return moving_parts.hover_keys(values, 2.0)


def _row(key):
    frame, loc, rot = key
    return (frame,) + tuple(loc) + tuple(rot)


def _assert_loops(values):
    keys = _keys(values)
    assert keys[0][0] == 0 and keys[-1][0] == LOOP
    first, last = _row(keys[0])[1:], _row(keys[-1])[1:]
    assert all(abs(a - b) < 1e-9 for a, b in zip(first, last)), (values, first, last)


@pytest.mark.parametrize("motion", MOTIONS)
def test_each_motion_alone_loops_without_a_jump(motion):
    _assert_loops(_mix(**{motion: 0.5}))


@pytest.mark.parametrize("values", [
    _mix(bob=0.3, tilt=0.3),  # a boat
    _mix(bob=0.3, circle=0.5),  # a drone
    _mix(bob=1.0, sway=1.0, tilt=1.0, circle=1.0),  # everything at once
    _mix(sway=0.7, circle=0.2, tilt=0.9),
])
def test_any_mix_loops_without_a_jump(values):
    _assert_loops(values)


@pytest.mark.parametrize("motion", MOTIONS)
def test_each_period_is_a_whole_fraction_of_the_loop(motion):
    period = moving_parts.hover_period(motion)
    assert LOOP % period == 0, (motion, period)  # whole cycles in the loop, so the mix repeats at the loop's end


def test_each_motion_repeats_after_its_own_period():
    for motion in MOTIONS:
        period = moving_parts.hover_period(motion)
        a = [_row(k) for k in _keys(_mix(**{motion: 0.8})) if k[0] + period <= LOOP]
        b = {k[0]: k for k in (_row(k) for k in _keys(_mix(**{motion: 0.8})))}
        for row in a:
            later = b[row[0] + period]
            assert all(abs(x - y) < 1e-9 for x, y in zip(row[1:], later[1:])), (motion, row[0])


def test_the_keys_run_from_the_rest_pose_and_each_axis_moves_only_for_its_motion():
    assert _keys(_mix())[0][1:] == ((0.0, 0.0, 0.0), (0.0, 0.0))  # the rest pose at frame 0 with nothing on
    for frame, loc, rot in _keys(_mix(bob=0.5)):
        assert loc[0] == 0 and loc[1] == 0 and rot == (0.0, 0.0)  # bob is up and down only
    for frame, loc, rot in _keys(_mix(sway=0.5)):
        assert loc[1] == 0 and loc[2] == 0 and rot == (0.0, 0.0)  # sway is side to side only
    for frame, loc, rot in _keys(_mix(tilt=0.5)):
        assert loc == (0.0, 0.0, 0.0)  # tilt rocks in place
    for frame, loc, rot in _keys(_mix(circle=0.5)):
        assert loc[2] == 0 and rot == (0.0, 0.0)  # circle is a flat drift, with no lean when tilt is 0


def test_tilt_zero_keeps_the_object_level_while_it_sways_and_circles():
    for frame, loc, rot in _keys(_mix(sway=0.9, circle=0.9)):
        assert rot == (0.0, 0.0)


def test_tilt_leans_into_the_sway_direction():
    # Sway velocity is cos of its phase: at frame 0 the object moves toward +x, so the top leans toward +x (pitch positive).
    frame, loc, rot = _keys(_mix(sway=0.5, tilt=0.5))[0]
    assert frame == 0 and rot[1] > 0
    # Just past a quarter of a sway period (frame 14 of 30) it moves back toward -x: the lean reverses.
    later = next(k for k in _keys(_mix(sway=0.5, tilt=0.5)) if k[0] == 14)
    assert later[2][1] < 0


def test_tilt_leans_into_the_circle_tangent():
    # At frame 0 the circle moves toward +y (tangent (0, 1)): the top leans toward +y, which is a negative roll.
    frame, loc, rot = _keys(_mix(circle=0.5, tilt=0.5))[0]
    assert frame == 0 and rot[0] < 0 and abs(rot[1]) < 1e-12


def test_a_low_setting_moves_less_than_a_high_one():
    low = max(abs(k[1][2]) for k in _keys(_mix(bob=0.2)))
    high = max(abs(k[1][2]) for k in _keys(_mix(bob=0.9)))
    assert 0 < low < high


def test_the_rig_pass_gets_the_values_only_when_one_is_on(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    monkeypatch.setattr(rig, "hover_for", lambda sc: _mix(bob=0.4, circle=0.1))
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
    assert json.loads(seen["args"][seen["args"].index("--hover") + 1]) == _mix(bob=0.4, circle=0.1)
    assert seen["params"][rig.HOVER_PARAM] == _mix(bob=0.4, circle=0.1)


@pytest.mark.parametrize("values", [
    _mix(bob=1.0), _mix(bob=0.3, tilt=0.3), _mix(bob=0.5, circle=0.5), _mix(bob=1.0, sway=1.0, tilt=1.0, circle=1.0),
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
    monkeypatch.setattr(rig, "hover_for", lambda sc: _mix(bob=0.5))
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
    assert math.isclose(json.loads(seen["args"][seen["args"].index("--hover") + 1])["bob"], 0.5)
