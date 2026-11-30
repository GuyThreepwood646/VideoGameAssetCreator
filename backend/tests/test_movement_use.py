"""What a vehicle's "How does it move?" changes after the picture: which round pieces count as wheels, the body's collision
shapes, the wheel check, what the hand off says, and a hover beside moving parts."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from tests import test_moving_pack, test_moving_part_unmarked, test_moving_parts as shapes, test_vehicle_movement as tv
from vgac import autopilot, check_tiers, colliders, declared_parts as dp, guidance
from vgac.blender import moving_parts as mp
from vgac.stages import export, rig

api = tv.api


def _turned(v, deg):
    return trimesh.transform_points(v, trimesh.transformations.rotation_matrix(np.radians(deg), (0, 0, 1)))


def _cart(deg=0.0, lift=0.0):
    """Two wheels on the ground and, when asked for, a third round piece at the side: turned or off the ground."""
    parts = [shapes.torus(centre=(0.0, 1.0, 0.4), R=0.3, r=0.1), shapes.torus(centre=(0.0, -1.0, 0.4), R=0.3, r=0.1)]
    if deg or lift:
        v, f = shapes.torus(centre=(0.0, 0.0, 0.4 + lift), R=0.3, r=0.1)
        parts.append((_turned(v, deg) + [2.0, 0.0, 0.0], f))
    co, faces, at = [], [], 0
    for v, f in parts:
        co.append(v)
        faces.append(f + at)
        at += len(v)
    return np.concatenate(co), np.concatenate(faces)


@pytest.mark.parametrize("deg, lift", [(90, 0.0), (0, 1.0)])
def test_only_round_pieces_that_can_roll_the_vehicle_are_its_wheels(deg, lift):
    co, faces = _cart(deg, lift)
    assert len(mp.find_pieces(co, faces, [], kind="spin")[1]) == 3  # round, so a prop's search takes it
    _, pieces, info = mp.find_pieces(co, faces, [], kind="spin", info=True, rolls=True)
    assert len(pieces) == 2 and all(abs(i["axis"][0]) > 0.99 and i["centre"][2] < 0.5 for i in info)


def test_a_vehicle_that_does_not_face_the_front_keeps_wheels_that_agree():
    co, faces = _cart()
    co = np.asarray(_turned(co, 90))
    assert len(mp.find_pieces(co, faces, [], kind="spin", rolls=True)[1]) == 2
    one = len(co) // 2
    assert mp.find_pieces(co[:one], faces[: len(faces) // 2], [], kind="spin", rolls=True)[1] == []


def test_a_placed_point_is_never_held_to_rolling():
    co, faces = _cart(90)
    seed = co[np.argmax(co[:, 0])]
    assert len(mp.find_pieces(co, faces, [seed], kind="spin", rolls=True)[1]) == 1


def test_the_vehicle_search_asks_for_rolling_wheels_and_never_for_blades():
    parts = [{"name": "wheels", "kind": "spin"}, {"name": "propeller", "kind": "spin"}]
    assert [(r["name"], r.get("rolls")) for r in dp.for_shape(parts, [], "vehicle")] == [("wheels", True)]
    assert [(r["name"], r.get("rolls")) for r in dp.for_shape(parts, [], "prop_rigid")] == [("wheels", None)]


@pytest.mark.parametrize("name, prompt, says", [
    ("Ship", "a spaceship", ["jets"]), ("Ship", "a small space ship", ["jets"]), ("Bike", "a hoverbike", ["hover"]),
    ("Rescue", "a rescue helicopter", ["rotors"]), ("Drone", "a delivery drone", ["rotors"]),
    ("Ski", "a red jet ski", ["water"]), ("Train", "a steam train on railway tracks", ["rails"]),
    ("Dozer", "a yellow bulldozer", ["tracks"]), ("Cab", "a taxi", ["wheels"]), ("Tank", "a tank with wide tracks", ["tracks"]),
])
def test_the_words_of_a_description_are_read(name, prompt, says):
    assert dp.guess_movement(name, prompt) == says


def test_rotors_hang_in_the_air_unless_something_else_carries_the_vehicle():
    for also in ("wings", "wheels", "tracks"):
        assert dp.default_hover("vehicle", "x", "x", [also, "rotors"]) is None


# --- the body's collision shapes --------------------------------------------------------------------------------------


def test_the_bodys_collision_shapes_leave_the_moving_parts_out(tmp_path):
    scene = trimesh.Scene()
    scene.add_geometry(trimesh.creation.box((1, 1, 1), trimesh.transformations.translation_matrix((0, 1, 0))), node_name="body")
    scene.graph.update(frame_to="Hover", frame_from=scene.graph.base_frame)
    scene.graph.update(frame_to="wheels_1_Pivot", frame_from="Hover")
    scene.graph.update(frame_to="wheels_1", frame_from="wheels_1_Pivot")
    scene.add_geometry(trimesh.creation.box((1, 1, 1)), node_name="wheels_1_Mesh", parent_node_name="wheels_1")
    glb = tmp_path / "cart.glb"
    scene.export(str(glb))
    v, _ = colliders.load_glb_zup(glb)
    assert np.allclose([v[:, 2].min(), v[:, 2].max()], [0.5, 1.5])  # the body alone, not down to the wheel's -0.5


# --- the check ----------------------------------------------------------------------------------------------------------

FOUR = [{"name": "wheels", "kind": "spin", "node": f"wheels_{i}", "radius": 0.4, "pivot": [x, 0.4, z]}
        for i, (x, z) in enumerate([(0.8, 1.4), (-0.8, 1.4), (0.8, -1.4), (-0.8, -1.4)], start=1)]
SINGLE = [{**FOUR[0], "pivot": [0.0, 0.4, 0.0]}]


def test_a_wheel_with_none_facing_it_is_named():
    assert dp.unmatched_wheels(FOUR, 4.5) == []
    assert dp.unmatched_wheels(FOUR[:3], 4.5) == ["back left"]
    bike = [{**FOUR[0], "pivot": [0.0, 0.4, z]} for z in (1.0, -1.0)]
    assert dp.unmatched_wheels(bike, 2.0) == []


@pytest.mark.parametrize("rows, name, prompt, ok, says", [
    (FOUR, "Van", "a van", True, "4 wheels"),
    (FOUR[:3], "Van", "a van", False, "back right"),
    ([], "Van", "a van", False, "none were found"),
    (SINGLE, "Van", "a van", False, "Only one wheel"),
    (SINGLE, "Barrow", "a wheelbarrow", True, "One wheel"),
])
def test_a_vehicle_on_wheels_is_told_what_was_found(tmp_path, monkeypatch, rows, name, prompt, ok, says):
    monkeypatch.setattr(rig, "hover_for", lambda sc: dict(dp.HOVER_OFF))
    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])

    async def blender(_script, args, **_k):
        rep = {"ok": bool(rows), "reason": None if rows else rig.NO_PIECE, "parts": rows, "clips": [], "size_m": 4.5}
        (tmp_path / "moving_parts.json").write_text(json.dumps(rep), encoding="utf-8")
        for f in ("rig_moving.glb", "anim.glb"):
            (tmp_path / f).write_bytes(b"x")

    sc = test_moving_part_unmarked._sc(tmp_path, [{"name": "wheels", "kind": "spin"}], blender, "vehicle")
    sc.asset.name, sc.asset.prompt = name, prompt
    (c,) = [c for c in asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb")) if c["name"] == "wheels_found"]
    c = guidance.describe_check(c)
    assert c["passed"] is ok and says in c["help"]


# --- the hand off -------------------------------------------------------------------------------------------------------


DOOR = [{"name": "door", "kind": "hinge"}]


@pytest.mark.parametrize("parts, movement, prompt, told", [
    (DOOR, None, "a pickup truck with a door stripe", True),
    ([], None, "a pickup truck", True),
    ([], ["wheels"], "a wagon with no wheels", True),  # an answer wins over the description
    ([{"name": "propeller", "kind": "spin"}], ["wheels", "rotors"], "a plane", True),
    ([{"name": "casters", "kind": "spin"}], ["wheels"], "a trolley", False),
    ([{"name": "wheels", "kind": "spin"}, *DOOR], None, "a pickup truck", False),
    (DOOR, None, "a truck with no wheels", False),
    ([], ["hover"], "a pickup truck", False),
    ([], ["none"], "a pickup truck", False),
    ([], None, "a thing", False),
])
def test_a_vehicle_on_wheels_with_no_wheel_part_is_told_and_not_stopped(tmp_path, monkeypatch, parts, movement, prompt, told):
    monkeypatch.setattr(rig, "hover_for", lambda sc: dict(dp.HOVER_OFF))
    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])

    async def blender(_script, _args, **_k):
        (tmp_path / "moving_parts.json").write_text(json.dumps({"ok": False, "reason": rig.NO_PIECE, "parts": []}), encoding="utf-8")

    sc = test_moving_part_unmarked._sc(tmp_path, parts, blender, "vehicle")
    sc.asset.name, sc.asset.prompt, sc.asset.movement = "Thing", prompt, movement
    checks = asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb")) or []
    found = [guidance.describe_check(c) for c in checks if c["name"] == "wheel_part"]
    assert bool(found) is told
    for c in found:
        assert c["passed"] is False and c["severity"] == "warn" and check_tiers.tier_of(c) == "look"
        assert ("untick" in c["help"]) is bool(movement) and "leave it" in c["help"]
        for stop in ("block", "never"):
            assert autopilot.attention_reason(SimpleNamespace(stage="rig", metrics={"checks": [c]}), stop) is None


@pytest.mark.parametrize("before", [None, ["wheels"]])
def test_saving_wheels_as_the_warning_says_adds_the_part(api, before):
    client, pid = api
    a = tv._make(client, pid, name="Pickup", prompt="a pickup truck", parts=DOOR, **({"movement": before} if before else {})).json()
    assert not any(p["kind"] == "spin" for p in a["parts"])

    def put(body):
        return client.put(f"/api/assets/{a['id']}", json=body).json()

    if before:
        put({"movement": []})
    assert any(p["kind"] == "spin" for p in put({"movement": ["wheels"]})["parts"])


def test_the_manifest_says_each_wheels_size_and_place(tmp_path):
    clips = tmp_path / "anim_clips.json"
    clips.write_text(json.dumps({"parts": FOUR}))
    sc = SimpleNamespace(file=lambda key: clips if key == "anim_clips" else None)
    rows = export._moving_manifest(sc, {"parts": [{"node": r["node"], "lods": {}} for r in FOUR]})
    assert [(r["place"], r["radius"]) for r in rows] == [("front left", 0.4), ("front right", 0.4), ("back left", 0.4), ("back right", 0.4)]
    assert export.movement_manifest(SimpleNamespace(category="vehicle", movement=["rails"], name="x", prompt="x")) == ["rails"]
    assert export.movement_manifest(SimpleNamespace(category="prop_rigid", movement=None, name="a car", prompt="")) is None


def test_the_unity_lines_say_how_fast_to_turn_the_wheels():
    lines = export.parts_howto("Assets/VGAC/Van/Van.prefab", ["Wheels: Spin (WheelsSpeed)", "Door: Closed, Opening, Open, Closing (DoorOpen)"],
                               FOUR, ["wheels"])
    assert any('SetFloat("WheelsSpeed", speed / 2.51f)' in x for x in lines)  # 2 pi 0.4
    assert any('SetBool("DoorOpen", true)' in x for x in lines)
    mixed = export.parts_howto("p", ["Wheels: Spin (WheelsSpeed)"], [FOUR[0], {**FOUR[1], "radius": 0.9}], ["wheels"])
    assert any("different sizes" in x for x in mixed)
    hover = export.parts_howto("p", ["Hover: Hover (HoverSpeed)", "Fan: Spin (FanSpeed)"], [], ["hover"])
    assert any("HoverSpeed" in x for x in hover) and any("Fan turns by itself" in x for x in hover) and any("raise it" in x for x in hover)
    assert export.parts_howto("p", [], None, None) == []


HOVER = """
if parts:
    root = bpy.data.objects.new("Hover", None); bpy.context.scene.collection.objects.link(root)
    for o in [o for o in objs if o.parent is None]:
        o.parent = root
    root.animation_data_create()
    act = bpy.data.actions.new("hover|Hover"); root.animation_data.action = act
    for f, z in ((0, 0.0), (30, 0.1), (60, 0.0)):
        root.location = (0, 0, z); root.keyframe_insert(data_path="location", index=2, frame=f)
    root.animation_data.action = None
    tr = root.animation_data.nla_tracks.new(); tr.name = "hover"
    st = tr.strips.new("hover", 0, act)
    if hasattr(st, "action_slot") and len(getattr(act, "slots", [])):
        st.action_slot = act.slots[0]
    root.location = (0, 0, 0)
    objs.append(root)
"""


def test_a_hover_keeps_its_clip_beside_a_moving_part(tmp_path, monkeypatch):
    cut = "for o in objs:\n    o.select_set(True)\n"
    assert test_moving_pack.MAKE.count(cut) == 1
    monkeypatch.setattr(test_moving_pack, "MAKE", test_moving_pack.MAKE.replace(cut, HOVER + cut))
    _, rep = test_moving_pack._pack(tmp_path, parts=True)
    assert rep["clips"] == ["hover", "lid_open"]
    frames = rep["fbx_clip_frames"]
    assert set(frames) == {"hover", "lid_open"}
    (a, b), (c, d) = sorted(frames.values())
    assert a < b < c < d  # one after the other on the one take


# --- the setup ----------------------------------------------------------------------------------------------------------


def test_does_not_move_leaves_step_5_out_and_moving_brings_it_back(api):
    client, pid = api
    a = tv._make(client, pid, movement=["none"]).json()
    assert a["make_it_move"] is False

    def put(body):
        return client.put(f"/api/assets/{a['id']}", json=body).json()

    b = put({"movement": ["wheels"]})
    assert b["make_it_move"] is True and b["parts"] == tv.WHEELS
    assert put({"movement": ["none"]})["make_it_move"] is False
    assert tv._make(client, pid, name="Cart 2", movement=["none"], make_it_move=True).json()["make_it_move"] is True
