""""How big is it?": the person's answer on the asset, the app's reading when there is none, and what step 4 takes."""

from __future__ import annotations

import pytest

from vgac import asset_size, main, redo, step_defaults
from vgac.db import Asset, Project, Version, session_factory
from vgac.stages import prep as prep_stage

from test_api import client, fake_execute, wait_job  # noqa: F401  (fixtures)
from test_redo_choices import engines, flow, jobs, used  # noqa: F401  (the card-free run harness)


def test_the_answer_comes_after_a_version_s_own_size_and_before_the_description():
    answer = {"size_m": 3.0, "axis": "height"}
    assert prep_stage.resolve_size("humanoid", {}, "a knight, 1.5 m tall")["size_m"] == 1.5
    got = prep_stage.resolve_size("humanoid", {}, "a knight, 1.5 m tall", answer)
    assert (got["size_m"], got["size_source"], got["size_axis"]) == (3.0, "asset", "height")
    assert prep_stage.resolve_size("humanoid", {"size_m": 2.0}, "a knight", answer)["size_source"] == "chosen"


def test_a_building_s_answer_is_its_footprint_and_height_on_the_grid():
    cat = {"id": "environment"}
    answer = asset_size.clean("environment", {"grid_footprint": "2x2", "grid_height": 3, "size_m": 9})
    assert answer == {"grid_footprint": "2x2", "grid_height": 3}
    assert prep_stage.resolve_grid(cat, {}, answer) == {"grid_m": 1, "grid_footprint": "2x2", "grid_height": 3}
    assert prep_stage.resolve_grid(cat, {"grid_footprint": "4x4"}, answer)["grid_footprint"] == "4x4"
    assert asset_size.clean("environment", {"grid_footprint": "auto"}) is None


@pytest.mark.parametrize("value", [None, {}, {"size_m": ""}])
def test_an_unanswered_field_stores_nothing(value):
    assert asset_size.clean("prop_rigid", value) is None


def test_a_size_out_of_range_is_refused():
    with pytest.raises(ValueError):
        asset_size.clean("prop_rigid", {"size_m": 1000})


@pytest.mark.parametrize("category, text, source, because", [
    ("humanoid", "a knight, 6 ft tall", "description", 'read from "6 ft tall" in your description'),
    ("quadruped", "a brown dog", "object", "the usual size of a dog"),
    ("prop_rigid", "an odd thing", "category", "the usual size for this kind of asset: no size is written in the description"),
])
def test_the_reading_says_where_it_came_from(category, text, source, because):
    got = asset_size.reading(category, text)
    assert (got["source"], got["because"]) == (source, because)


def _asset(**values) -> str:
    with session_factory()() as db:
        p = Project(name="P")
        db.add(p)
        db.commit()
        a = Asset(project_id=p.id, name="x", category="prop_rigid", style_preset="painted", platform_target="pc_mid", prompt="a crate")
        for k, v in values.items():
            setattr(a, k, v)
        db.add(a)
        db.commit()
        return a.id


def test_the_answer_is_stored_edited_and_taken_back(settings):
    aid = _asset()
    with session_factory()() as db:
        out = main.update_asset(aid, main.AssetPatch(size={"size_m": 2.5}), db)
        assert out["size"] == {"size_m": 2.5, "axis": "longest"}
        assert main.update_asset(aid, main.AssetPatch(name="y"), db)["size"] == {"size_m": 2.5, "axis": "longest"}
        assert main.update_asset(aid, main.AssetPatch(size={}), db)["size"] is None


def test_a_size_set_at_step_4_becomes_the_answer(settings):
    aid = _asset()
    with session_factory()() as db:
        a = db.get(Asset, aid)
        main._remember_size(db, a, "mesh", {"size_m": 9})
        assert a.size is None
        main._remember_size(db, a, "prep", {"smooth_angle": 40})
        assert a.size is None
        main._remember_size(db, a, "prep", {"size_m": 1.2})
        assert a.size == {"size_m": 1.2, "axis": "longest"}


def test_a_later_edit_of_the_answer_replaces_an_earlier_version_s_size(settings):
    aid = _asset(size={"size_m": 3.0, "axis": "longest"})
    with session_factory()() as db:
        v = Version(asset_id=aid, stage="prep", status="done")
        v.params, v.resolved = {"size_m": 1.2, "smooth_angle": 40}, {"size_m": 1.2}
        db.add(v)
        db.commit()
        for mode in ("tune", "again"):
            got = redo.carried(db, v, mode)[0]
            assert "size_m" not in got and got["smooth_angle"] == 40, mode
        a = db.get(Asset, aid)
        a.size = None
        db.commit()
        assert redo.carried(db, v, "tune")[0]["size_m"] == 1.2


def test_step_4_takes_the_answer_and_says_so(settings, engines, jobs):
    f = flow(settings, jobs)
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep")
    assert first.metrics["size_source"] == "description"
    f.set_asset(size_json='{"size_m": 2.2, "axis": "height"}')
    for redone in (f.tune(first), f.again(first)):
        assert used(redone)["size_m"] == 2.2 and redone.metrics["size_source"] == "asset"
        assert "size_m" not in redone.params and "size_change" not in redone.metrics


def test_a_saved_default_never_holds_a_size():
    assert step_defaults.clean_stage("prep", {"size_m": 2.0, "grid_height": 3, "smooth_angle": 40}) == {"smooth_angle": 40.0}


def test_a_variant_keeps_the_answer_and_the_reading_is_served(client, fake_execute):  # noqa: F811
    p = client.post("/api/projects", json={"name": "P"}).json()
    a = client.post(f"/api/projects/{p['id']}/assets", json={"name": "crate", "category": "prop_rigid", "style_preset": "painted",
                                                             "prompt": "a crate", "size": {"size_m": 1.5}}).json()
    assert a["size"] == {"size_m": 1.5, "axis": "longest"}
    run = client.post(f"/api/assets/{a['id']}/stages/concept/run", json={}).json()
    assert wait_job(client, run["job"]["id"])["status"] == "done"
    variant = client.post(f"/api/assets/{a['id']}/variants", json={"change": "painted red"}).json()["asset"]
    assert variant["size"] == a["size"]
    got = client.get("/api/size-reading", params={"category": "quadruped", "prompt": "a dog"}).json()
    assert got["size_m"] == 0.9 and got["because"] == "the usual size of a dog"


def test_a_size_written_for_a_building_reaches_the_grid_fit(settings, engines, jobs):
    """The grid lists stop at 4 squares and 4 m; a written size has no such limit: step 4 scales to it, then fits the grid."""
    f = flow(settings, jobs, prompt="a stone hut, 6 m wide")
    f.set_asset(category="environment")
    f.run("turnaround")
    f.run("mesh")
    first = f.run("prep")
    assert first.metrics["size_source"] == "description" and used(first)["size_m"] == 6
    args = [str(a) for script, got in engines.blender_calls if script == "prep.py" for a in got]
    assert args[args.index("--size") + 1] == "6.0" and args[args.index("--size-axis") + 1] == "horizontal"
    assert args[args.index("--grid") + 1] == "1" and args[args.index("--grid-footprint") + 1] == "auto"
