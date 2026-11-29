"""Make it move (the rig step) on an asset (db.Asset.make_it_move): off by default for a solid object or a building.

With it off the autopilot and the stage parents skip the rig step, so the clean-up leads to export. The person can turn
it on at any time; the other categories keep it on.
"""

from __future__ import annotations

import pytest

from vgac import autopilot, pipeline

from test_api import _project_asset, client, fake_execute, wait_job  # noqa: F401  (fixtures and helpers)
from test_category_routes import FULL_ROUTE, _steps_run, _wait


@pytest.fixture(autouse=True)
def _fast_polling(monkeypatch):
    monkeypatch.setattr(autopilot, "POLL_SECONDS", 0.02)


SOLID_ROUTE = ["concept", "turnaround", "mesh", "prep", "export"]


@pytest.mark.parametrize("category", ["prop_rigid", "environment"])
def test_new_solid_object_and_building_start_with_move_off(client, category):
    p, a = _project_asset(client, category=category)
    assert a["make_it_move"] is False


@pytest.mark.parametrize("category", ["humanoid", "vehicle", "quadruped", "prop_articulated"])
def test_other_categories_start_with_move_on(client, category):
    p, a = _project_asset(client, category=category)
    assert a["make_it_move"] is True


def test_skipped_stages_and_parents_follow_the_asset_setting():
    assert pipeline.skipped_stages("prop_rigid", False) == {"rig"}
    assert pipeline.skipped_stages("prop_rigid") == set()
    assert pipeline.skipped_stages("material", True) == {"turnaround"}
    assert pipeline.skipped_stages("material", False) == {"turnaround", "rig"}
    assert pipeline.previous_stage("prop_rigid", "export", False) == "prep"
    assert pipeline.previous_stage("prop_rigid", "export") == "rig"
    assert pipeline.previous_stage("humanoid", "export") == "rig"


def test_autopilot_skips_the_rig_step_and_export_builds_on_clean_up(client, fake_execute):
    p, a = _project_asset(client, category="prop_rigid")
    fake_execute.clear()
    client.post(f"/api/assets/{a['id']}/autopilot", json={"until_stage": "export", "stop_on": "never"})
    st = _wait(client, a["id"])
    assert st["status"] == "done", st
    assert _steps_run(fake_execute) == SOLID_ROUTE
    full = client.get(f"/api/assets/{a['id']}").json()
    assert "rig" not in full["selected"]
    assert full["stages"]["export"][0]["parent_version_id"] == full["selected"]["prep"]


def test_turning_it_on_puts_the_rig_step_back(client, fake_execute):
    p, a = _project_asset(client, category="environment")
    assert client.put(f"/api/assets/{a['id']}", json={"make_it_move": True}).json()["make_it_move"] is True
    fake_execute.clear()
    client.post(f"/api/assets/{a['id']}/autopilot", json={"until_stage": "export", "stop_on": "never"})
    assert _wait(client, a["id"])["status"] == "done"
    assert _steps_run(fake_execute) == FULL_ROUTE


def test_other_categories_are_unchanged(client, fake_execute):
    p, a = _project_asset(client, category="vehicle")
    fake_execute.clear()
    client.post(f"/api/assets/{a['id']}/autopilot", json={"until_stage": "export", "stop_on": "never"})
    assert _wait(client, a["id"])["status"] == "done"
    assert _steps_run(fake_execute) == FULL_ROUTE


def test_a_rig_kept_before_move_was_turned_off_is_never_an_export_input(settings):
    """With Make it move off the rig is not looked up for export: the export's parent is the kept Clean up version, and
    an old rig stays only in the history (StageContext.selected_version)."""
    from vgac import jobs
    from vgac.db import Asset, Project, Version, session_factory
    from vgac.stages import base as stage_base

    with session_factory()() as db:
        p = Project(name="P")
        db.add(p)
        db.commit()
        a = Asset(project_id=p.id, name="crate", category="prop_rigid", style_preset="painted",
                  platform_target="mobile_low", prompt="x", make_it_move=False)
        db.add(a)
        db.commit()
        prep = Version(asset_id=a.id, stage="prep", status="done", selected=True)
        db.add(prep)
        db.commit()
        rig = Version(asset_id=a.id, stage="rig", status="done", selected=True, parent_version_id=prep.id)
        db.add(rig)
        db.commit()
        exp = Version(asset_id=a.id, stage="export", status="running", parent_version_id=prep.id)
        db.add(exp)
        db.commit()
        exp_id, rig_id = exp.id, rig.id
    ctx = jobs.JobContext(job_id="j", instance="a", payload={}, settings=settings, clients={}, _progress_cb=lambda f, m: None)
    with session_factory()() as db:
        sc = stage_base.StageContext(ctx, db, db.get(Version, exp_id))
        assert sc.selected_version("rig") is None
        assert sc.stage_version("rig") is None
        assert db.get(Version, rig_id).selected is True  # kept in the history, not deleted
    with session_factory()() as db:
        asset = db.get(Asset, db.get(Version, exp_id).asset_id)
        asset.make_it_move = True  # turned back on: the kept rig is an input again
        db.commit()
    with session_factory()() as db:
        sc = stage_base.StageContext(ctx, db, db.get(Version, exp_id))
        assert sc.selected_version("rig").id == rig_id


@pytest.mark.parametrize("names, expected", [(["lid"], True), (["Door"], True), (["handle"], False), ([], False)])
def test_a_named_moving_part_is_on_by_default_at_setup(client, names, expected):
    p = client.post("/api/projects", json={"name": "P"}).json()
    body = {"name": "chest", "category": "prop_rigid", "style_preset": "painted", "prompt": "a chest"}
    if names:
        body["parts"] = [{"name": n} for n in names]
    a = client.post(f"/api/projects/{p['id']}/assets", json=body).json()
    assert a["make_it_move"] is expected


def test_the_person_answer_wins_over_a_named_moving_part(client):
    p = client.post("/api/projects", json={"name": "P"}).json()
    off = client.post(f"/api/projects/{p['id']}/assets", json={"name": "chest", "category": "prop_rigid", "style_preset": "painted",
                                                              "prompt": "a chest", "parts": [{"name": "lid"}], "make_it_move": False}).json()
    assert off["make_it_move"] is False


def test_the_parts_lookup_says_whether_a_name_moves(client):
    assert client.get("/api/declared-parts/moving", params={"category": "prop_rigid", "name": ["lid"]}).json() == {"moving": True}
    assert client.get("/api/declared-parts/moving", params={"category": "prop_rigid", "name": ["handle"]}).json() == {"moving": False}
    assert client.get("/api/declared-parts/moving", params={"category": "nope", "name": ["lid"]}).status_code == 400
