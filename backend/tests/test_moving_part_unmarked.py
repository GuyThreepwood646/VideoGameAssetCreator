"""An unmarked declared moving part is a failed check the app shows as likely to show in the game (honest Ready), and its
sentence is the plain question that names the parts to mark. Autopilot stops on it once after step 5 through the likely
tier, not through a STOP_AND_ASK entry (F16)."""

from __future__ import annotations

from types import SimpleNamespace

from vgac import autopilot, check_headlines, check_tiers, declared_parts, guidance, quality


import pytest  # noqa: E402

from vgac.stages import rig  # noqa: E402


@pytest.fixture(autouse=True)
def _no_hover(monkeypatch):
    """These tests stub the points; the Hover slider is read from the parts file, so it is off here."""
    monkeypatch.setattr(rig, "hover_for", lambda sc: dict(declared_parts.HOVER_OFF))


def _unmarked():
    return quality.check("moving_parts", False, 0, 1, vars={"moved": [], "unplaced": ["gate leaf"], "not_found": []})


def test_an_unmarked_moving_part_is_likely_to_show():
    assert check_tiers.tier_of({"name": "moving_parts", "passed": False}) == "likely"


def test_the_sentence_names_the_part_and_says_how_to_mark_it():
    text = guidance.describe_check(_unmarked())["help"]
    assert "gate leaf" in text
    assert "step 5" in text and "Make it move again" in text
    assert "not rigged yet" not in text


def test_the_headline_is_plain_and_has_no_numbers():
    assert check_headlines.headline_for("moving_parts")
    assert not any(ch.isdigit() for ch in check_headlines.headline_for("moving_parts"))


def test_autopilot_stops_once_after_step_5_on_an_unmarked_part():
    described = guidance.describe_check(_unmarked())
    reason = autopilot.attention_reason(SimpleNamespace(stage="rig", metrics={"checks": [described]}), "block")
    assert reason and "gate leaf" in reason


def test_a_marked_part_does_not_stop_autopilot():
    ok = quality.check("moving_parts", True, 1, 1, vars={"moved": ["gate leaf"], "unplaced": [], "not_found": []})
    assert autopilot.attention_reason(SimpleNamespace(stage="rig", metrics={"checks": [guidance.describe_check(ok)]}), "block") is None


# --- which cases are which check (rig._cut_moving_parts) ----------------------------------------------------------------
# moving_parts (likely): a declared part with no points, or a point that found no piece when the Blender pass ran.
# moving_cut (look): the Blender pass itself failed, so the points were never tried.

import asyncio  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

from vgac.stages import rig  # noqa: E402


def _sc(tmp: Path, parts, blender, category="prop_articulated"):
    return SimpleNamespace(asset=SimpleNamespace(parts=parts, category=category), set_params=lambda **k: None, set_metrics=lambda **k: None,
                           progress=lambda *a, **k: None, dir=tmp, register=lambda *a, **k: None,
                           settings=SimpleNamespace(blender_timeout_seconds=1), blender=blender)


def test_a_failed_blender_pass_is_a_look_check_not_a_likely_one(tmp_path, monkeypatch):
    async def boom(*args, **kwargs):
        raise RuntimeError("Blender crashed")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [{"name": "gate leaf", "kind": "hinge", "locations": [[0, 0, 0]]}])
    checks = asyncio.run(rig._cut_moving_parts(_sc(tmp_path, [{"name": "gate leaf", "kind": "hinge"}], boom), tmp_path / "m.glb"))
    assert [c["name"] for c in checks] == ["moving_cut"]
    assert check_tiers.tier_of(checks[0]) == "look"


def test_a_point_that_finds_no_piece_is_still_likely(tmp_path, monkeypatch):
    async def ran_but_found_nothing(sc, args):
        report = Path(args[args.index("--report") + 1])
        report.write_text(json.dumps({"ok": True, "parts": [], "clips": []}), encoding="utf-8")

    async def blender(script, args, **kwargs):
        await ran_but_found_nothing(None, args)

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [{"name": "gate leaf", "kind": "hinge", "locations": [[0, 0, 0]]}])
    checks = asyncio.run(rig._cut_moving_parts(_sc(tmp_path, [{"name": "gate leaf", "kind": "hinge"}], blender), tmp_path / "m.glb"))
    assert [c["name"] for c in checks] == ["moving_parts"]
    assert checks[0]["passed"] is False and check_tiers.tier_of(checks[0]) == "likely"


def test_an_unmarked_slide_alone_is_only_the_likely_check(tmp_path, monkeypatch):
    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    checks = asyncio.run(rig._cut_moving_parts(_sc(tmp_path, [{"name": "drawer", "kind": "slide"}], None), tmp_path / "m.glb"))
    assert [c["name"] for c in checks] == ["moving_parts"] and check_tiers.tier_of(checks[0]) == "likely"


def test_a_declared_part_with_no_points_reaches_the_pass_and_needs_no_click_when_found(tmp_path, monkeypatch):
    seen = {}

    async def blender(script, args, **kwargs):
        parts = json.loads(Path(args[args.index("--parts") + 1]).read_text(encoding="utf-8"))["parts"]
        seen["parts"] = parts
        out_rig, anim = Path(args[1]), Path(args[2])
        out_rig.write_bytes(b"g")
        anim.write_bytes(b"g")
        Path(args[args.index("--report") + 1]).write_text(json.dumps(
            {"ok": True, "parts": [{"name": "lid", "kind": "hinge", "piece": 1, "pivot": [0, 0.3, -0.3], "axis": [-1, 0, 0]}], "clips": []}),
            encoding="utf-8")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    sc = _sc(tmp_path, [{"name": "lid", "kind": "hinge"}, {"name": "drawer", "kind": "slide"}], blender)
    checks = asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb"))
    assert [(p["name"], p["locations"]) for p in seen["parts"]] == [("lid", [])]  # the slide is not sent: it needs points
    assert checks[0]["name"] == "moving_parts" and checks[0]["vars"]["unplaced"] == ["drawer"]
    assert checks[0]["vars"]["moved"] == ["lid"]


def test_a_part_the_shape_search_misses_is_left_out_with_a_note(tmp_path, monkeypatch):
    async def blender(script, args, **kwargs):
        Path(args[args.index("--report") + 1]).write_text(json.dumps({"ok": True, "parts": [], "clips": []}), encoding="utf-8")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    checks = asyncio.run(rig._cut_moving_parts(_sc(tmp_path, [{"name": "wheels", "kind": "spin"}], blender), tmp_path / "m.glb"))
    assert checks[0]["name"] == "moving_parts" and checks[0]["passed"] is True
    assert checks[0]["vars"]["searched"] == ["wheels"] and checks[0]["vars"]["unplaced"] == []


def test_a_declared_door_or_a_hinge_on_a_building_stays_unplaced_and_never_reaches_the_pass(tmp_path, monkeypatch):
    async def blender(script, args, **kwargs):
        raise AssertionError("the pass must not run")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    for parts, category in (([{"name": "door", "kind": "hinge"}], "prop_articulated"), ([{"name": "gate leaf", "kind": "hinge"}], "vehicle"),
                            ([{"name": "lid", "kind": "hinge"}], "environment")):
        checks = asyncio.run(rig._cut_moving_parts(_sc(tmp_path, parts, blender, category), tmp_path / "m.glb"))
        assert [c["name"] for c in checks] == ["moving_parts"] and checks[0]["vars"]["unplaced"] == [parts[0]["name"]]


def test_a_part_the_description_says_there_is_none_of_is_not_looked_for(tmp_path, monkeypatch):
    async def blender(script, args, **kwargs):
        raise AssertionError("the pass must not run")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    sc = _sc(tmp_path, [{"name": "wheel", "kind": "spin"}], blender, "vehicle")
    sc.asset.prompt = "A hovering noodle cart with no wheels, floating on two skids"
    checks = asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb"))
    assert [(c["name"], c["passed"]) for c in checks] == [("moving_parts", True)]
    text = guidance.describe_check(checks[0])["help"]
    assert "wheel" in text and "has none" in text and "Nothing was cut" in text


def test_a_search_that_finds_nothing_passes_with_a_note_not_a_failed_pass(tmp_path, monkeypatch):
    async def blender(script, args, **kwargs):
        Path(args[args.index("--report") + 1]).write_text(json.dumps({"ok": False, "reason": rig.NO_PIECE, "parts": []}), encoding="utf-8")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    checks = asyncio.run(rig._cut_moving_parts(_sc(tmp_path, [{"name": "wheel", "kind": "spin"}], blender, "vehicle"), tmp_path / "m.glb"))
    assert [(c["name"], c["passed"]) for c in checks] == [("moving_parts", True)]
    text = guidance.describe_check(checks[0])["help"]
    assert "No piece was found" in text and "step 5" in text and "retry" not in text and "cut free" not in text


def test_a_placed_point_that_finds_nothing_is_still_reported(tmp_path, monkeypatch):
    async def blender(script, args, **kwargs):
        Path(args[args.index("--report") + 1]).write_text(json.dumps({"ok": False, "reason": rig.NO_PIECE, "parts": []}), encoding="utf-8")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [{"name": "wheel", "kind": "spin", "locations": [[0, 0, 0]]}])
    checks = asyncio.run(rig._cut_moving_parts(_sc(tmp_path, [{"name": "wheel", "kind": "spin"}], blender, "vehicle"), tmp_path / "m.glb"))
    assert [(c["name"], c["passed"]) for c in checks] == [("moving_parts", False)]
    assert "No piece was found at the points of: wheel" in guidance.describe_check(checks[0])["help"]


def test_a_wheels_answer_wins_over_a_description_that_says_none(tmp_path, monkeypatch):
    sent = []

    async def blender(script, args, **kwargs):
        sent.extend(json.loads(Path(args[args.index("--parts") + 1]).read_text(encoding="utf-8"))["parts"])
        Path(args[args.index("--report") + 1]).write_text(json.dumps({"ok": True, "parts": [], "clips": []}), encoding="utf-8")

    monkeypatch.setattr(rig, "moving_points_for", lambda sc: [])
    sc = _sc(tmp_path, [{"name": "wheels", "kind": "spin"}], blender, "vehicle")
    sc.asset.prompt, sc.asset.movement = "a pod with no wheels", ["wheels"]
    asyncio.run(rig._cut_moving_parts(sc, tmp_path / "m.glb"))
    assert [p["name"] for p in sent] == ["wheels"]
