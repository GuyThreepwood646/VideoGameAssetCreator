"""Typed words resolved to the settings they would send (vgac/change_resolve.py, POST .../read-change)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from vgac import change_resolve, moves, read_change, reference, springs, srcproject
from vgac.change_resolve import Facts
from vgac.stages import face_detail, hair_detail, rig

from test_api import _project_asset, client, fake_execute, wait_job  # noqa: F401  (fixtures)

SAMPLES = {
    "prep": ["make it 2 m tall", "put the pivot in the centre", "flat shading", "mirror both sides", "try a different face",
             "the painted face is weaker", "remove the painted-on shadows"],
    "rig": ["remove the walk", "all moves slower", "tighter hit boxes", "the cape shouldn't sway", "arms further from the body",
            "curl the fingers less", "no hit box on the left forearm"],
}
METRICS = {"hitboxes": {"regions_found": ["head", "forearm_l", "forearm_r"]},
           "moves": [{"name": n, "made": True} for n in ("idle", "walk", "run", "turn_left", "turn_right", "attack", "jump_start",
                                                         "jump_loop", "jump_land", "crouch_idle", "roll")]}


def facts(category="humanoid", **kw):
    kw.setdefault("metrics", METRICS)
    return Facts(category, platform="pc_mid", **kw)


def read(stage, text, ran=None, **kw):
    return change_resolve.read_change(stage, facts(**kw), ran or {}, text)


@pytest.mark.parametrize("stage", list(SAMPLES))
def test_every_setting_sent_is_a_setting_of_that_step_with_a_value_it_takes(stage):
    names = {p["name"] for p in reference.STAGE_SCHEMAS[stage]} | {"face_fresh", "removed_moves", "size_axis"}
    sent = 0
    for text in SAMPLES[stage]:
        out = read(stage, text)
        for item in out["actions"]:
            assert item["line"] and item["kind"] in ("adjust", "again", "open", "none"), (text, item)
            if item["kind"] == "adjust":
                assert set(item["params"]) <= names, (text, item)
                reference.validate_params(stage, item["params"], "humanoid")
                assert item["scope"] and item["keeps"] and item["words"] in text, (text, item)
                sent += 1
    assert sent >= 5, stage


# Every setting the lines read as "now", and what the step itself takes when nothing is chosen.
STEP_DEFAULTS = {
    "springs": lambda c: springs.enabled(c, {})[0],
    "hitboxes": lambda c: rig.hitbox_params("pc_mid", {})["hitboxes"],
    "hitbox_fit": lambda c: rig.hitbox_params("pc_mid", {})["hitbox_fit"],
    "arm_pose": lambda c: rig.gait_arm_pose({}),
    "hand_pose": lambda c: rig.gait_hand_pose({}),
    "finger_curl": lambda c: rig.gait_finger_curl({}),
    "head_sway": lambda c: springs.head_options({}, "")["head_sway"],
    "move_size": lambda c: next(p["default"] for p in reference.STAGE_SCHEMAS["rig"] if p["name"] == "move_size"),
    "move_speed": lambda c: next(p["default"] for p in reference.STAGE_SCHEMAS["rig"] if p["name"] == "move_speed"),
    "neutral_pose": lambda c: False,
    "symmetric": lambda c: False,
    "pivot": lambda c: reference.category(c).get("pivot") or "base",
    "shading": lambda c: "auto",
    "delight": lambda c: "auto",
    "face_detail": lambda c: True,
    "face_strength": lambda c: face_detail.strength_of({}),
    "face_sides": lambda c: True,
    "hair_detail": lambda c: hair_detail.on({}),
    "hair_strength": lambda c: hair_detail.strength_of({}),
    "source_project": lambda c: srcproject.on({}, c),
}


def test_the_default_a_line_reads_is_the_one_the_step_takes_for_every_kind_that_has_the_setting():
    checked = 0
    categories = [p.stem for p in (Path(reference.__file__).parent / "data" / "categories").glob("*.yaml")]
    for category in categories:
        for stage in ("prep", "rig"):
            for name, default in STEP_DEFAULTS.items():
                if not change_resolve.has_setting(stage, category, name):
                    continue
                assert change_resolve.effective(name, {}, Facts(category, platform="pc_mid")) == default(category), (category, name)
                checked += 1
    assert checked > 60
    assert change_resolve.effective("face_detail", {}, Facts("humanoid", face_matters=False)) is False


def test_every_action_on_every_kind_sends_only_settings_that_kind_has():
    args = {"size": {"m": 1.0, "axis": "any"}, "pivot": "center", "shading": "flat", "symmetric": "on", "face_paint": "off",
            "hair_detail": "weaker", "remove_shadows": "on", "picture_paint": "off", "move_add": "jump", "move_remove": "walk",
            "move_only": ["walk"], "move_size": "big", "move_speed": "slow", "hitboxes": "none", "hitbox_fit": "snug",
            "hitbox_region_off": "head", "hitbox_region_on": "neck", "sway": "off", "head_sway": "none", "arm_pose": "open",
            "hand_pose": "fist", "finger_curl": "less", "neutral_clip": "on", "separate_arm": "left", "points": "left"}
    prep = ["size", "size_ask", "face_forward", "pivot", "shading", "symmetric", "face_paint", "new_face", "cheek_paint_off", "hair_detail",
            "hair_style", "remove_shadows", "picture_paint", "touch_up_describe", "touch_up_shape", "touch_up_glow", "go_rig"]
    rigged = ["move_add", "move_remove", "move_only", "moves_panel", "move_size", "move_speed", "hitboxes", "hitbox_fit",
              "hitbox_region_off", "hitbox_region_on", "sway", "head_sway", "arm_pose", "hand_pose", "finger_curl", "neutral_clip",
              "separate_arm", "points", "hover", "rig_again", "go_prep"]
    for path in (Path(reference.__file__).parent / "data" / "categories").glob("*.yaml"):
        category = path.stem
        for stage, actions in (("prep", prep), ("rig", rigged)):
            for action in actions:
                item = change_resolve.resolve(stage, facts(category), {}, action, args.get(action))
                assert item["line"], (category, action)
                for name in item.get("params") or {}:
                    if name in ("face_fresh", "removed_moves", "size_axis"):
                        continue
                    assert change_resolve.has_setting(stage, category, name), (category, action, name)


def test_a_move_is_taken_off_with_the_moves_panels_list_and_the_library_moves_stay():
    out = read("rig", "remove the walk")
    assert out["params"] == {"removed_moves": ["walk"]} and "moves" not in out["params"]
    jump = read("rig", "remove the jump")["params"]["removed_moves"]
    assert jump == ["jump_start", "jump_loop", "jump_land"]
    back = read("rig", "add a jump", ran={"removed_moves": jump + ["roll"]})
    assert back["params"] == {"removed_moves": ["roll"]}
    assert read("rig", "add a jump")["actions"][0]["kind"] == "none"
    assert read("rig", "add a slither")["actions"][0]["kind"] in ("open", "none")


def test_two_changes_of_one_list_add_up_into_one_set_of_settings():
    out = read("rig", "remove the walk and remove the roll")
    assert out["params"] == {"removed_moves": ["walk", "roll"]}


def test_a_value_already_set_is_said_and_nothing_is_sent():
    out = read("rig", "tighter hit boxes", ran={"hitbox_fit": "snug"})
    assert [i["kind"] for i in out["actions"]] == ["none"] and "already" in out["actions"][0]["line"] and out["params"] == {}


def test_a_size_says_what_it_replaces_and_how_it_is_measured():
    answered = read("prep", "make it 2 m tall", size_answer={"size_m": 4.5, "axis": "height"})["actions"][0]
    assert "2 m" in answered["line"] and "4.5 m (your answer)" in answered["line"] and "ground to the top" in answered["line"]
    assert "points you placed" in answered["keeps"]
    guessed = read("prep", "make it 2 m", reading={"size_m": 4.5})["actions"][0]
    assert "4.5 m (the app’s reading)" in guessed["line"]
    built = read("prep", "make it 2 m", ran={"size_m": 0.6}, reading={"size_m": 4.5}, metrics={"size_source": "category"})["actions"][0]
    assert "0.6 m (the app’s reading)" in built["line"]
    for text in ("make it 2 m wide", "make it 2 m long"):
        item = read("prep", text)["actions"][0]
        assert item["kind"] == "open" and item["knob"] == "size_m" and "measured from the ground" in item["line"], text


def test_what_stays_follows_the_rig_steps_reuse_rules():
    assert set(change_resolve.SCOPES) >= set(rig.HITBOX_PARAMS)
    for text in SAMPLES["rig"]:
        params = read("rig", text)["params"]
        assert set(params) <= set(rig.HITBOX_PARAMS) | set(rig.MOVES_PARAMS), (text, params)
    keeps = read("rig", "all moves slower", metrics={**METRICS, "weights_fix": rig.WEIGHTS_FIX})["actions"][0]["keeps"]
    assert keeps == "The skeleton is not made again: the moves are made again."
    assert "older rig" in read("rig", "all moves slower")["actions"][0]["keeps"]
    assert read("rig", "all moves slower", metrics={"rigid": True})["actions"][0]["kind"] == "none"


def test_a_setting_that_reaches_past_one_part_says_so():
    item = read("rig", "the cape shouldn't sway")["actions"][0]
    assert "whole character" in item["line"] and "cannot be switched alone" in item["scope"]


def test_every_box_example_at_steps_4_and_5_is_read():
    text = (Path(__file__).resolve().parents[2] / "frontend" / "src" / "help.ts").read_text(encoding="utf8")
    block = text[text.index("const CHANGE_EXAMPLES"):]
    block = block[:block.index("\n}")]  # other tables further down are keyed by the same group names
    groups = dict(re.findall(r"^  (prop|creature|vehicle|scenery): \{(.*)\},?\r?$", block, re.M))
    kinds = {None: "humanoid", "prop": "prop_rigid", "creature": "quadruped", "vehicle": "vehicle", "scenery": "environment"}
    examples = []
    for group, category in kinds.items():
        for stage, verb in (("prep", "Clean up for the game"), ("rig", "Make it move")):
            if group is None:
                at = text.index(f"verb: '{verb}'")
                found = re.search(r"placeholder: 'e\.g\. ([^']+)'", text[at:at + 400])
            else:
                found = re.search(rf"\b{stage}: 'e\.g\. ([^']+)'", groups[group])
            assert found, (group, stage)
            examples.append((stage, category, found[1]))
    assert len(examples) == 10
    for stage, category, example in examples:
        got, unread = read_change.read(stage, category, example)
        assert got and not unread, (stage, category, example)


def _built(client):  # noqa: F811
    p, a = _project_asset(client)
    for stage in ("concept", "turnaround", "mesh", "prep", "rig"):
        out = client.post(f"/api/assets/{a['id']}/stages/{stage}/run", json={}).json()
        out = out[0] if isinstance(out, list) else out
        assert wait_job(client, out["job"]["id"])["status"] == "done"
    return a, client.get(f"/api/assets/{a['id']}").json()


def test_reading_starts_no_job_and_adds_no_version(client, fake_execute):  # noqa: F811
    a, full = _built(client)
    count, jobs = sum(len(v) for v in full["stages"].values()), len(fake_execute)
    r = client.post(f"/api/versions/{full['selected']['rig']}/read-change", json={"text": "all moves slower, make it pop"})
    assert r.status_code == 200, r.text
    assert [i["action"] for i in r.json()["actions"]] == ["move_speed"] and r.json()["not_understood"]
    assert r.json()["kept"] == {"none_kept": False, "from_kept": True} and r.json()["busy"] is False
    assert sum(len(v) for v in client.get(f"/api/assets/{a['id']}").json()["stages"].values()) == count and len(fake_execute) == jobs
    assert client.post(f"/api/versions/{full['selected']['concept']}/read-change", json={"text": "x"}).status_code == 400


def test_a_confirmed_change_makes_a_new_version_kept_only_where_none_was(client, fake_execute):  # noqa: F811
    a, full = _built(client)
    kept = full["selected"]["rig"]
    read = client.post(f"/api/versions/{kept}/read-change", json={"text": "all moves slower"}).json()
    new = client.post(f"/api/versions/{kept}/adjust", json={"params": read["params"]}).json()
    wait_job(client, new["job"]["id"])
    assert new["version"]["params"]["move_speed"] == "slow"
    assert client.get(f"/api/assets/{a['id']}").json()["selected"]["rig"] == kept
    client.post(f"/api/versions/{kept}/reject")
    after = client.post(f"/api/versions/{new['version']['id']}/read-change", json={"text": "all moves faster"}).json()
    assert after["kept"]["none_kept"] is True
