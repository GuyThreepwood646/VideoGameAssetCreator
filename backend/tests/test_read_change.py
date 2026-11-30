"""The word rules for typed changes (vgac/read_change.py): the action each kind of sentence gives, and which give
none."""

from __future__ import annotations

import pytest

from vgac import read_change

CASES = [
    ("prep", "humanoid", "more wear on the armour", [("touch_up_describe", "any")]),
    ("prep", "prop_rigid", "make it 40 cm long", [("size", {"m": 0.4, "axis": "length"})]),
    ("prep", "humanoid", "a knight with a 2 metre long sword", []),
    ("prep", "humanoid", "a scar on his left cheek", [("touch_up_describe", "left")]),
    ("prep", "humanoid", "try a different face", [("new_face", None)]),
    ("prep", "prop_rigid", "not so shiny", [("touch_up_describe", "any")]),
    ("prep", "vehicle", "it faces the wrong way", [("face_forward", None)]),
    ("prep", "prop_rigid", "put the pivot in the middle, not the base", [("pivot", "center")]),
    ("prep", "vehicle", "make it a bit bigger", [("size_ask", None)]),
    ("prep", "humanoid", "leave the face alone", []),
    ("prep", "vehicle", "make it drive faster", []),
    ("prep", "humanoid", "give him a hat", [("go_concept", None)]),
    ("rig", "humanoid", "smoother bending at the left elbow", []),
    ("rig", "humanoid", "no hit box on the left forearm", [("hitbox_region_off", "forearm_l")]),
    ("rig", "humanoid", "no hit boxes", [("hitboxes", "none")]),
    ("rig", "humanoid", "remove the crouch and the roll", [("move_remove", "crouch"), ("move_remove", "roll")]),
    ("rig", "humanoid", "don't remove the jump", []),
    ("rig", "humanoid", "only idle, walk and run", [("move_only", ["idle", "run", "walk"])]),
    ("rig", "humanoid", "his right arm is stuck to his side", [("separate_arm", "right")]),
    ("rig", "vehicle", "the left door should open", [("points", "left")]),
    ("rig", "vehicle", "it should bob up and down more", [("hover", None)]),
    ("rig", "humanoid", "the cape shouldn't sway", [("sway", "off")]),
    ("rig", "humanoid", "make the walk angrier", [("moves_panel", None)]),
    ("rig", "quadruped", "all the moves are too fast", [("move_speed", "slow")]),
    ("rig", "humanoid", "open only the left hand", []),
    ("rig", "humanoid", "play footsteps when walking", []),
]


@pytest.mark.parametrize("step,category,text,want", CASES, ids=[c[2] for c in CASES])
def test_sentence(step, category, text, want):
    got, _unread = read_change.read(step, category, text)
    assert [(a["action"], a["arg"]) for a in got] == want


def test_a_clause_not_understood_is_reported():
    got, unread = read_change.read("rig", "humanoid", "remove the crouch and make it pop, please")
    assert [a["action"] for a in got] == ["move_remove"] and unread
