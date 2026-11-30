"""Step 6's ready-to-drive Unity prefab (off by default): which vehicles get one, and what the export passes on."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from vgac import drive, reference
from vgac.stages import export

ROOT = Path(__file__).resolve().parents[2]


def wheel(n, x, z, r=0.35, y=None, axis=(1.0, 0.0, 0.0), name="wheels"):
    return {"name": name, "kind": "spin", "node": f"{name}_{n}", "pivot": [x, r if y is None else y, z], "axis": list(axis),
            "radius": r}


def car(size=1.0):
    return [wheel(i, x * size, z * size, 0.35 * size) for i, (x, z) in
            enumerate([(0.8, 1.4), (-0.8, 1.4), (0.8, -1.4), (-0.8, -1.4)], start=1)]


def test_four_wheels_front_steer_rear_push_at_any_size():
    for size in (1.0, 0.1, 3.0):
        got = drive.plan(car(size), ["wheels"])
        assert got["ok"], got
        assert [r["steer"] for r in got["wheels"]] == [True, True, False, False]
        assert [r["drive"] for r in got["wheels"]] == [False, False, True, True]


def test_three_and_six_wheels():
    trike = [wheel(1, 0.0, 1.4), wheel(2, 0.8, -1.4), wheel(3, -0.8, -1.4)]
    got = drive.plan(trike, [])
    assert got["ok"] and [r["steer"] for r in got["wheels"]] == [True, False, False]
    six = car() + [wheel(5, 0.8, 0.0), wheel(6, -0.8, 0.0)]
    got = drive.plan(six, ["wheels"])
    assert got["ok"] and sum(r["steer"] for r in got["wheels"]) == 2 and sum(r["drive"] for r in got["wheels"]) == 4


def test_too_few_or_unmatched_wheels_are_refused_plainly():
    for n in (0, 1, 2):
        got = drive.plan(car()[:n], ["wheels"])
        assert not got["ok"] and "at least 3 wheels" in got["reason"] and f"cut {n} wheel" in got["reason"]
    # three of four found: one corner has nothing facing it
    got = drive.plan(car()[:3], ["wheels"])
    assert not got["ok"] and "no wheel facing it" in got["reason"] and "back left" in got["reason"]
    row = [wheel(i, 0.8, z) for i, z in enumerate((1.4, 0.0, -1.4), start=1)]
    assert not drive.plan(row, ["wheels"])["ok"]


def test_other_ways_of_moving_are_refused():
    for key in ("hover", "tracks", "legs", "rails", "water", "wings", "rotors", "none"):
        got = drive.plan(car(), [key])
        assert not got["ok"] and drive.NOT_DRIVEN[key] in got["reason"]
        assert not drive.plan(car(), ["wheels", key])["ok"]
    assert drive.plan(car(), ["wheels", "jets"])["ok"]
    assert "Hover is on" in drive.plan(car(), ["wheels"], hover_clip=True)["reason"]
    # a one-wheeled barrow with legs hears about its wheel, not its legs
    assert "at least 3 wheels" in drive.plan(car()[:1], ["wheels", "legs"])["reason"]


def test_tilted_axle_spare_and_other_spinning_parts():
    tilted = car()
    tilted[0]["axis"] = [0.88, 0.0, 0.47]
    assert "axle" in drive.plan(tilted, ["wheels"])["reason"]
    spare = car() + [wheel(5, 0.0, -2.0, y=1.0)]
    got = drive.plan(spare, ["wheels"])
    assert got["ok"] and len(got["wheels"]) == 4 and "spare" in got["notes"][0]
    fan = car() + [wheel(1, 0.0, 2.0, name="propeller", axis=(0.0, 0.0, 1.0))]
    assert drive.plan(fan, ["wheels"])["ok"]
    inset = car()
    inset[1]["pivot"][0] = -0.55
    got = drive.plan(inset, ["wheels"])
    assert got["ok"] and "further in" in got["notes"][0]


def test_setting_is_off_by_default_and_vehicles_only():
    spec = {p["name"]: p for p in reference.STAGE_SCHEMAS["export"]}["drive_prefab"]
    assert spec["type"] == "boolean" and spec["default"] is False and spec["categories"] == ["vehicle"]


def _sc(tmp_path, category="vehicle", parts=None, movement=None, hover=False):
    clips = [{"name": "wheels_spin"}] + ([{"name": "hover"}] if hover else [])
    (tmp_path / "anim_clips.json").write_text(json.dumps({"parts": parts or [], "clips": clips}), encoding="utf-8")
    asset = SimpleNamespace(category=category, movement=movement, name="a buggy", prompt="a buggy")
    return SimpleNamespace(dir=tmp_path, asset=asset)


def test_importer_arguments_only_with_the_tick(tmp_path):
    sc = _sc(tmp_path, parts=car(), movement=["wheels"])
    assert export._drive_args(sc, {}) == {} and export._drive_args(sc, {"drive_prefab": False}) == {}
    assert not (tmp_path / "drive.json").exists()
    assert export._drive_args(_sc(tmp_path, category="prop_rigid"), {"drive_prefab": True}) == {}
    sc = _sc(tmp_path, parts=car(), movement=["wheels"])
    got = export._drive_args(sc, {"drive_prefab": True})
    assert got == {"-vgacDrive": tmp_path / "drive.json"}
    assert json.loads((tmp_path / "drive.json").read_text(encoding="utf-8"))["ok"] is True
    export._drive_args(_sc(tmp_path, parts=car(), movement=["wheels"], hover=True), {"drive_prefab": True})
    assert "Hover is on" in json.loads((tmp_path / "drive.json").read_text(encoding="utf-8"))["reason"]


def test_the_open_editor_hand_off_takes_the_drive_file_along(tmp_path):
    src, proj = tmp_path / "src", tmp_path / "proj"
    src.mkdir()
    (src / "Car.fbx").write_bytes(b"x")
    (src / "drive.json").write_text("{}", encoding="utf-8")
    export.handoff_to_editor(src, proj, "Car", {"-vgacInput": src, "-vgacName": "Car", "-vgacDrive": src / "drive.json"}, [],
                             {"version": 31})
    folder = export.handoff_folder(proj, "Car")
    assert (folder / "drive.json").is_file()
    assert json.loads((folder / "vgac_import.json").read_text(encoding="utf-8"))["arguments"]["-vgacDrive"] == "drive.json"


def test_a_project_that_could_not_compile_the_script_is_named(tmp_path):
    (tmp_path / "Packages").mkdir()
    (tmp_path / "ProjectSettings").mkdir()
    manifest, settings = tmp_path / "Packages" / "manifest.json", tmp_path / "ProjectSettings" / "ProjectSettings.asset"
    manifest.write_text('{"com.unity.modules.vehicles": "1.0.0"}', encoding="utf-8")
    settings.write_text("  activeInputHandler: 0\n", encoding="utf-8")
    assert drive.project_problem(tmp_path) == ""
    settings.write_text("  activeInputHandler: 1\n", encoding="utf-8")
    assert "Input System" in drive.project_problem(tmp_path)
    manifest.write_text("{}", encoding="utf-8")
    assert "Vehicles module" in drive.project_problem(tmp_path)


def test_the_script_travels_into_a_project_and_a_newer_one_stays(tmp_path):
    src = ROOT / "unity-sandbox" / export.DRIVE_SCRIPT_REL
    assert export.drive_script_version(src) == 1
    dest = tmp_path / export.DRIVE_SCRIPT_REL
    assert export.sync_drive_script(src, dest)["action"] == "copied"
    assert export.sync_drive_script(src, dest)["action"] == "current"
    dest.write_text("// VgacDrive Version 9\n", encoding="utf-8")
    assert export.sync_drive_script(src, dest)["action"] == "kept_newer"


def test_finish_card_lines():
    assert drive.howto({}) == []
    assert "press Play" in drive.howto({"drivePrefab": "Assets/VGAC/Car/Car (drive).prefab"})[0]
    assert drive.howto({"driveMessage": "it hovers."}) == ["No ready-to-drive prefab: it hovers."]


def test_a_refused_vehicle_leaves_no_script_in_the_project(tmp_path):
    """The drive script is copied into a person's project only when a drive prefab can be built there."""
    proj = tmp_path / "proj"
    (proj / "Assets").mkdir(parents=True)
    script = proj / export.DRIVE_SCRIPT_REL
    plan = tmp_path / "drive.json"
    plan.write_text(json.dumps(drive.plan(car()[:1], ["wheels"])), encoding="utf-8")
    importer: dict = {}
    export._drive_into_project({"-vgacDrive": plan}, ROOT / "unity-sandbox", proj, importer)
    assert not script.exists() and not script.parent.exists() and importer == {}
    plan.write_text(json.dumps(drive.plan(car(), ["wheels"])), encoding="utf-8")
    export._drive_into_project({"-vgacDrive": plan}, ROOT / "unity-sandbox", proj, importer)
    assert script.is_file() and importer["drive_script"]["action"] == "copied"
    export._drive_into_project({}, ROOT / "unity-sandbox", tmp_path / "other", {})
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize("ticked", [True, False])
def test_the_tick_goes_with_a_redo_and_into_the_project_import(settings, tmp_path, monkeypatch, ticked):
    """Chosen on one export, Try again and Fine-tune carry it, and the later "Export to Unity" reads what the version
    ran with. Unticked, no version records it and no importer argument names it."""
    from vgac import pipeline, redo
    from vgac.db import Asset, Project, session_factory
    from vgac.jobs import JobContext
    from vgac.stages.base import StageContext

    seen = []

    async def fake_import(sc_, name, params):
        seen.append(export._drive_args(_sc(tmp_path, parts=car(), movement=["wheels"]), params))

    monkeypatch.setattr(export, "import_into_project", fake_import)
    with session_factory()() as db:
        p = Project(name="P", unity_project_path=str(tmp_path))
        db.add(p)
        db.commit()
        a = Asset(project_id=p.id, name="a buggy", category="vehicle", style_preset="painted", platform_target="pc_mid", prompt="a buggy")
        db.add(a)
        db.commit()
        first = pipeline.new_version(db, a, "export", None, {"drive_prefab": True} if ticked else {})
        ctx = JobContext(job_id="j", instance="host", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
        sc = StageContext(ctx, db, first)
        if ticked:
            sc.set_params(drive_prefab=True)  # the step records it only when asked for
        for mode in ("tune", "again"):
            params = redo.carried(db, first, mode)[0]
            assert params.get("drive_prefab", False) is ticked
            assert ("drive_prefab" in params) is ticked
        assert ("drive_prefab" in first.resolved) is ticked
        monkeypatch.setattr(StageContext, "file", lambda self, key: tmp_path / "a.fbx")
        monkeypatch.setattr(export, "asset_export_name", lambda sc_: "a_buggy")
        asyncio.run(export.send_to_unity(sc))
    assert bool(seen[0].get("-vgacDrive")) is ticked
