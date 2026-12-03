"""The automatic build around a step 1 picture drawn from the person's one picture: one stop with its own sentence, a
build that waits for a drawing on its way, a failed redraw, the card moving to the new picture, and the guard that
never paints from the words after a failed drawing. Same stand-in engine as test_partial_jobs."""

from __future__ import annotations

import asyncio
import time

import pytest

from test_partial_jobs import (_upload, asset, car_photo, client, create, drawn_person, engine, head_photo,  # noqa: F401
                               offered, version, wait_job)
from vgac import compose, guidance, partial
from vgac.stages import base as stage_base


@pytest.fixture
def held(engine, monkeypatch):
    """The stand-in painter waits while engine["hold"] is set, so a drawing can be caught on its way."""
    comfy = stage_base.StageContext.comfy

    async def waiting(self, graph, *a, **k):
        t0 = time.time()
        while engine.get("hold") and time.time() - t0 < 20:
            await asyncio.sleep(0.02)
        return await comfy(self, graph, *a, **k)

    monkeypatch.setattr(stage_base.StageContext, "comfy", waiting)
    return engine


def state(client, aid):
    return client.get(f"/api/assets/{aid}/autopilot").json()


def settle(client, aid, timeout=30.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = state(client, aid)
        if s["status"] != "running":
            return s
        time.sleep(0.05)
    raise AssertionError(state(client, aid))


def start(client, aid, **body):
    r = client.post(f"/api/assets/{aid}/autopilot", json={"until_stage": "turnaround", "stop_on": "block", **body})
    assert r.status_code == 200, r.text
    return r.json()


def _project(client):
    return client.post("/api/projects", json={"name": "P"}).json()["id"]


@pytest.mark.parametrize("stop_on", ["block", "warn"])
def test_one_stop_with_its_own_sentence(client, engine, offered, stop_on):
    pid = _project(client)
    a, v = drawn_person(client, pid)
    start(client, a["id"], stop_on=stop_on)
    s = settle(client, a["id"])
    assert s["status"] == "paused" and s["stage"] == "concept" and s["version_id"] == v["id"]
    assert s["reason"] == guidance.STOP_PART and v["id"] in s["asked"]
    start(client, a["id"], stop_on=stop_on)  # Continue: no second question
    s = settle(client, a["id"])
    assert s["stage"] != "concept" or s["status"] == "done"


def test_never_does_not_stop(client, engine, offered):
    pid = _project(client)
    a, v = drawn_person(client, pid)
    start(client, a["id"], stop_on="never")
    s = settle(client, a["id"])
    assert s["reason"] != guidance.STOP_PART and "concept" in s["stages_done"]


def test_a_whole_picture_changed_stops_with_its_sentence(client, engine, offered):
    pid = _project(client)
    a = create(client, pid, build={"shows": "whole", "details": "They wear a wide straw hat."}, image=head_photo())
    wait_job(client, a["compose"]["job"]["id"])
    start(client, a["id"])
    assert settle(client, a["id"])["reason"] == guidance.STOP_CHANGE


def test_build_started_during_a_redraw_waits_then_shows_the_new_picture(client, held, offered):
    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    held["hold"] = True
    r = client.post(f"/api/assets/{a['id']}/stages/concept/complete", json={"build": {"shows": "part"}})
    new = r.json()["version"]["id"]
    start(client, a["id"])
    time.sleep(0.3)
    assert state(client, a["id"])["status"] == "running"
    # A Fix of step 2 sent now would be built on the old picture: refused.
    fix = client.post(f"/api/assets/{a['id']}/autopilot", json={"fix": {"stage": "turnaround", "params": {}}})
    assert fix.status_code == 409 and fix.json()["detail"] == guidance.PARTIAL_DRAWING_NOW
    held["hold"] = False
    s = settle(client, a["id"])
    assert s["status"] == "paused" and s["version_id"] == new and s["reason"] == guidance.STOP_PART


def test_failed_redraw_pauses_at_the_kept_picture(client, held, offered):
    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    held["hold"] = True
    client.post(f"/api/assets/{a['id']}/stages/concept/complete", json={"build": {"shows": "part"}})
    start(client, a["id"])
    time.sleep(0.3)
    held["fail"] = True
    held["hold"] = False
    s = settle(client, a["id"])
    assert s["status"] == "paused" and s["version_id"] == a["upload"]["version"]["id"]
    assert s["reason"].startswith(guidance.REDRAW_FAILED)


def test_the_card_moves_to_the_new_picture_from_a_later_step(client, engine, offered):
    from vgac import autopilot

    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    old = a["upload"]["version"]["id"]
    autopilot._set(a["id"], status="paused", stage="prep", version_id="x", reason="r", asked=[old, "other"])
    r = client.post(f"/api/assets/{a['id']}/stages/concept/complete", json={"build": {"shows": "part"}})
    wait_job(client, r.json()["job"]["id"])
    s = state(client, a["id"])
    new = r.json()["version"]["id"]
    assert s["stage"] == "concept" and s["version_id"] == new and s["status"] == "paused"
    assert old not in s["asked"] and new in s["asked"] and s["reason"] == guidance.STOP_PART


def test_old_picture_leaves_asked_on_an_idle_asset_and_nothing_else_changes(client, engine, offered):
    from vgac import autopilot

    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    old = a["upload"]["version"]["id"]
    autopilot._set(a["id"], status="done", stage=None, asked=[old])
    before = state(client, a["id"])
    r = client.post(f"/api/assets/{a['id']}/stages/concept/complete", json={"build": {"shows": "part"}})
    wait_job(client, r.json()["job"]["id"])
    after = state(client, a["id"])
    assert after["asked"] == [] and after["status"] == "done"
    assert {k: v for k, v in after.items() if k not in ("asked", "updated_at")} == {k: v for k, v in before.items() if k not in ("asked", "updated_at")}


def test_failed_first_drawing_never_paints_from_the_words(client, engine, offered):
    pid = _project(client)
    engine["fail"] = True
    a = create(client, pid, build={"shows": "part"}, image=head_photo(), prompt="A woman")
    assert wait_job(client, a["compose"]["job"]["id"])["status"] == "error"
    engine["fail"] = False
    start(client, a["id"])
    s = settle(client, a["id"])
    assert s["status"] == "error" and s["reason"] == guidance.DRAWN_BROKEN
    assert not engine["comfy"]  # nothing painted


def test_fine_tune_through_the_fix_path_fails_and_keeps_the_drawing(client, engine, offered):
    pid = _project(client)
    a, v = drawn_person(client, pid)
    start(client, a["id"], fix={"stage": "concept", "params": {"seed": 5}})
    settle(client, a["id"])
    concept = asset(client, a["id"])["stages"]["concept"]
    tuned = [x for x in concept if x["parent_version_id"] == v["id"]]
    assert tuned and tuned[0]["status"] == "error" and guidance.PARTIAL_NO_FINE_TUNE in tuned[0]["error"]
    assert version(client, v["id"])["selected"] is True


def test_another_picture_kept_meanwhile_stays_kept(client, held, offered):
    from own_images_helpers import b64

    pid = _project(client)
    a = _upload(client, pid, prompt="A woman")
    up = client.post(f"/api/assets/{a['id']}/stages/concept/upload", json={"image": b64(car_photo())})
    wait_job(client, up.json()["job"]["id"])
    held["hold"] = True
    r = client.post(f"/api/assets/{a['id']}/stages/concept/complete", json={"build": {"shows": "part"}})
    client.post(f"/api/versions/{up.json()['version']['id']}/select")
    held["hold"] = False
    wait_job(client, r.json()["job"]["id"])
    assert version(client, r.json()["version"]["id"])["selected"] is False
    assert version(client, up.json()["version"]["id"])["selected"] is True
    assert asset(client, a["id"])["build"] is None  # its answers wait until it is kept
    client.post(f"/api/versions/{r.json()['version']['id']}/select")
    assert asset(client, a["id"])["build"]["shows"] == "part"  # kept later: the answers come with it


def test_the_hook_twice_changes_nothing(client, engine, offered):
    pid = _project(client)
    a, v = drawn_person(client, pid)
    before = asset(client, a["id"])
    compose.after_drawing("concept.compose", v["id"], a["id"])
    assert asset(client, a["id"]) == before


def test_resume_with_no_step_leaves_a_redraw_carried_on_past_set_aside(client, held, offered):
    from vgac import autopilot

    pid = _project(client)
    a, v = drawn_person(client, pid)
    held["hold"] = True
    r = client.post(f"/api/assets/{a['id']}/stages/concept/complete", json={"build": {"shows": "part", "details": "Their feet are bare."}})
    client.post(f"/api/jobs/{r.json()['job']['id']}/cancel")
    held["hold"] = False
    wait_job(client, r.json()["job"]["id"])
    autopilot._set(a["id"], status="paused", stage="turnaround", stopped_by_user=True)
    client.post(f"/api/assets/{a['id']}/resume", json={})
    stopped = version(client, r.json()["version"]["id"])
    assert stopped["error"] != "cancelled"  # set aside, not brought back
    assert version(client, v["id"])["selected"] is True


def test_column_is_added_to_an_old_library(settings, tmp_path):
    from sqlalchemy import create_engine, text

    from vgac import db

    eng = create_engine("sqlite:///" + (tmp_path / "old.sqlite").as_posix())
    db.Base.metadata.create_all(eng)
    with eng.begin() as conn:
        conn.execute(text("ALTER TABLE asset DROP COLUMN build_json"))
    db._ensure_columns(eng)
    with eng.begin() as conn:
        assert "build_json" in {r[1] for r in conn.execute(text("PRAGMA table_info(asset)")).fetchall()}
    eng.dispose()


def test_stop_reason_follows_the_mark():
    class V:
        metrics = {"drawn": {"shows": "whole"}}

    assert partial.stop_reason(V()) == guidance.STOP_CHANGE
    V.metrics = {"drawn": {"shows": "part"}}
    assert partial.stop_reason(V()) == guidance.STOP_PART
