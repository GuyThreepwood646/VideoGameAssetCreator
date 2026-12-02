"""Faults that failed before: the one set-aside rule and its callers, the two waits that go on after a step was set
aside, the guard for a picture that could not be prepared, Fine-tune of combined pictures, and the timing record of a
combine. The queue and the stage code run; graphics-card calls are the stand-ins of test_own_images_api.py."""

from __future__ import annotations

import pytest

from vgac import autopilot, hairlib, pipeline
from vgac.db import SET_ASIDE_ERROR, STOPPED_ERROR, Asset, Version, session_factory

from test_api import _project_asset, client, fake_execute, wait_job  # noqa: F401  (fixtures)
from test_stop_resume import _until, _versions, gate  # noqa: F401  (fixtures)


@pytest.fixture(autouse=True)
def _quick_poll(monkeypatch):
    monkeypatch.setattr(autopilot, "POLL_SECONDS", 0.05)


def _status(client, aid):  # noqa: F811
    return client.get(f"/api/assets/{aid}/autopilot").json()


def _end(client, aid, timeout=30):  # noqa: F811
    return _until(lambda: (s := _status(client, aid))["status"] in ("done", "error", "paused") and s, timeout=timeout)


def _built_to_concept(client, aid):  # noqa: F811
    r = client.post(f"/api/assets/{aid}/stages/concept/run", json={"params": {"seed": 3}}).json()
    assert wait_job(client, r["job"]["id"])["status"] == "done"


def _set_aside(aid, stages):
    with session_factory()() as db:
        return [v.id for v in pipeline.set_aside(db, db.get(Asset, aid), stages)]


def _running_step(client, aid, stage):  # noqa: F811
    r = client.post(f"/api/assets/{aid}/stages/{stage}/run", json={}).json()
    _until(lambda: client.get(f"/api/jobs/{r['job']['id']}").json()["status"] == "running")
    return r


def _stopped_step(client, aid, stage):  # noqa: F811
    r = _running_step(client, aid, stage)
    client.post(f"/api/assets/{aid}/stop", json={"stage": stage})
    _until(lambda: any(v["stopped"] for v in _versions(client, aid, stage)))
    return r


def _finished(client, aid, stage):  # noqa: F811
    r = client.post(f"/api/assets/{aid}/stages/{stage}/run", json={}).json()
    assert wait_job(client, r["job"]["id"])["status"] == "done"
    return r


# --- G17: the helper, for a step that is done, stopped, queued and running -------------------------------------------


def test_set_aside_handles_a_done_a_stopped_and_a_running_step(client, gate):  # noqa: F811
    p, a = _project_asset(client)
    aid = a["id"]
    gate["hold"] = False
    _built_to_concept(client, aid)
    done = _finished(client, aid, "turnaround")
    gate["hold"] = True
    stopped = _stopped_step(client, aid, "turnaround")
    running = _running_step(client, aid, "turnaround")

    changed = _set_aside(aid, ["turnaround"])
    ids = {x["version"]["id"] for x in (done, stopped, running)}
    assert set(changed) == ids
    by_id = {v["id"]: v for v in _versions(client, aid, "turnaround")}
    assert by_id[done["version"]["id"]]["status"] == "rejected" and by_id[done["version"]["id"]]["error"] is None
    assert by_id[stopped["version"]["id"]]["error"] == SET_ASIDE_ERROR
    assert by_id[running["version"]["id"]]["error"] == SET_ASIDE_ERROR and by_id[running["version"]["id"]]["status"] == "rejected"
    assert not any(v["selected"] for v in by_id.values())
    # The running one's job is cancelled, and neither stopped nor set-aside versions are offered for Resume.
    assert wait_job(client, running["job"]["id"])["status"] == "cancelled"
    gate["hold"] = False
    assert client.post(f"/api/assets/{aid}/resume", json={"stage": "turnaround"}).json()["resumed"] == []
    assert not [v for v in _versions(client, aid, "turnaround") if v["status"] == "done"]
    assert _versions(client, aid, "concept")[0]["selected"] is True  # a step outside the list is left alone


def test_set_aside_cancels_a_queued_version_so_it_never_runs(client, gate):  # noqa: F811
    p, a = _project_asset(client)
    aid = a["id"]
    gate["hold"] = False
    _built_to_concept(client, aid)
    gate["hold"] = True
    runs = [client.post(f"/api/assets/{aid}/stages/turnaround/run", json={}).json() for _ in range(5)]
    queued = [r for r in runs if client.get(f"/api/jobs/{r['job']['id']}").json()["status"] == "queued"]
    assert queued, "five held runs must leave one waiting"
    _set_aside(aid, ["turnaround"])
    for r in queued:
        assert client.get(f"/api/jobs/{r['job']['id']}").json()["status"] == "cancelled"
        v = client.get(f"/api/versions/{r['version']['id']}").json()
        assert v["status"] == "rejected" and v["error"] == SET_ASIDE_ERROR and not v["selected"]
    gate["hold"] = False


# --- G17: the callers (go back, a fix, the style rebuild) --------------------------------------------------------------------------------------------------


def _built_to_clean_up(client, aid):  # noqa: F811
    """Steps 1 to 4 finished and kept, then a stopped and a running step 5 (the held gate keeps the second running)."""
    gate_state = _built_to_concept(client, aid)
    kept = {s: _finished(client, aid, s)["version"]["id"] for s in ("turnaround", "mesh", "prep")}
    return kept, gate_state


def test_go_back_sets_aside_a_stopped_and_a_running_later_step(client, gate):  # noqa: F811
    p, a = _project_asset(client, category="prop_rigid")
    aid = a["id"]
    gate["hold"] = False
    _built_to_clean_up(client, aid)
    gate["hold"] = True
    stopped = _stopped_step(client, aid, "rig")
    running = _running_step(client, aid, "rig")
    gate["hold"] = False
    r = client.post(f"/api/assets/{aid}/autopilot", json={"stop_on": "never", "until_stage": "turnaround", "from_stage": "turnaround"})
    assert r.status_code == 200, r.text
    _end(client, aid)
    by_id = {v["id"]: v for v in _versions(client, aid, "rig")}
    assert by_id[stopped["version"]["id"]]["error"] == SET_ASIDE_ERROR
    assert by_id[running["version"]["id"]]["status"] == "rejected"
    assert client.post(f"/api/assets/{aid}/resume", json={"stage": "rig"}).json()["resumed"] == []


def test_a_fix_sets_aside_a_stopped_and_a_running_later_step(client, gate):  # noqa: F811
    p, a = _project_asset(client, category="prop_rigid")
    aid = a["id"]
    gate["hold"] = False
    _built_to_clean_up(client, aid)
    gate["hold"] = True
    stopped = _stopped_step(client, aid, "rig")
    running = _running_step(client, aid, "rig")
    gate["hold"] = False
    r = client.post(f"/api/assets/{aid}/autopilot", json={"stop_on": "never", "until_stage": "turnaround",
                                                           "fix": {"stage": "turnaround", "params": {}}})
    assert r.status_code == 200, r.text
    _end(client, aid)
    by_id = {v["id"]: v for v in _versions(client, aid, "rig")}
    assert by_id[stopped["version"]["id"]]["error"] == SET_ASIDE_ERROR
    assert by_id[running["version"]["id"]]["status"] == "rejected"
    assert client.post(f"/api/assets/{aid}/resume", json={"stage": "rig"}).json()["resumed"] == []


def test_a_style_rebuild_sets_aside_a_stopped_and_a_running_later_step(client, gate, monkeypatch):  # noqa: F811
    p, a = _project_asset(client, category="prop_rigid")
    aid = a["id"]
    gate["hold"] = False
    kept, _ = _built_to_clean_up(client, aid)
    gate["hold"] = True
    stopped = _stopped_step(client, aid, "rig")
    running = _running_step(client, aid, "rig")
    monkeypatch.setattr(autopilot, "start", lambda aid: {})
    with session_factory()() as db:
        hairlib.rebuild_with_style(db, db.get(Asset, aid), db.get(Version, kept["prep"]), "style_x")
    by_id = {v["id"]: v for v in _versions(client, aid, "rig")}
    assert by_id[stopped["version"]["id"]]["error"] == SET_ASIDE_ERROR
    assert by_id[running["version"]["id"]]["status"] == "rejected" and not by_id[running["version"]["id"]]["selected"]
    gate["hold"] = False


# --- G17: the waits that carry on after a step was set aside ------------------------------------------------------------


def _set_aside_raw(aid, stage):
    """What the helper does to a running step, written straight to the rows so this test needs nothing of the helper."""
    with session_factory()() as db:
        for v in db.query(Version).filter(Version.asset_id == aid, Version.stage == stage).all():
            if v.status in ("queued", "running"):
                v.status, v.error, v.selected = "rejected", SET_ASIDE_ERROR, False
        db.commit()


def test_a_build_waiting_for_a_step_that_is_set_aside_makes_it_again(client, gate):  # noqa: F811
    p, a = _project_asset(client, category="prop_rigid")
    aid = a["id"]
    gate["hold"] = False
    _built_to_concept(client, aid)
    gate["hold"] = True
    client.post(f"/api/assets/{aid}/autopilot", json={"stop_on": "never", "until_stage": "turnaround"})
    _until(lambda: any(v["status"] == "running" for v in _versions(client, aid, "turnaround")))
    first = _versions(client, aid, "turnaround")[0]["id"]
    _set_aside_raw(aid, "turnaround")
    gate["hold"] = False
    st = _end(client, aid)
    assert st["status"] == "done", st
    vs = _versions(client, aid, "turnaround")
    assert vs[0]["id"] == first and vs[0]["error"] == SET_ASIDE_ERROR
    assert len(vs) == 2 and vs[1]["status"] == "done" and vs[1]["selected"]


def test_a_fix_waiting_for_a_step_that_is_set_aside_goes_on(client, gate):  # noqa: F811
    p, a = _project_asset(client, category="prop_rigid")
    aid = a["id"]
    gate["hold"] = False
    _built_to_concept(client, aid)
    _finished(client, aid, "turnaround")
    gate["hold"] = True
    client.post(f"/api/assets/{aid}/autopilot", json={"stop_on": "never", "until_stage": "turnaround",
                                                      "fix": {"stage": "turnaround", "params": {}}})
    _until(lambda: any(v["status"] == "running" for v in _versions(client, aid, "turnaround")))
    _set_aside_raw(aid, "turnaround")
    gate["hold"] = False
    st = _end(client, aid)
    assert st["status"] == "done", st
    vs = _versions(client, aid, "turnaround")
    assert any(v["error"] == SET_ASIDE_ERROR for v in vs) and vs[-1]["status"] == "done" and vs[-1]["selected"]


# --- G22: the guard for a picture that could not be prepared --------------------------------------------------------------


def _version(aid, params, **fields):
    with session_factory()() as db:
        v = pipeline.new_version(db, db.get(Asset, aid), "concept", None, params)
        for k, val in fields.items():
            setattr(v, k, val)
        db.commit()
        return v.id


def test_a_stopped_picture_is_resumed_before_the_guard_looks(client, gate):  # noqa: F811
    p, a = _project_asset(client, category="prop_rigid")
    aid = a["id"]
    # An old failed upload, then a picture that was stopped: the build resumes the stopped picture and paints nothing else.
    _version(aid, {"source": "upload"}, status="error", error="could not read it", selected=False)
    gate["hold"] = True
    stopped = _stopped_step(client, aid, "concept")
    gate["hold"] = False
    client.post(f"/api/assets/{aid}/autopilot", json={"stop_on": "never", "until_stage": "concept"})
    st = _end(client, aid)
    assert st["status"] == "done", st.get("reason")
    got = {v["id"]: v for v in _versions(client, aid, "concept")}
    assert got[stopped["version"]["id"]]["status"] == "done"
    assert len(got) == 2


def test_only_the_newest_failed_upload_stops_the_build(client, gate):  # noqa: F811
    p, a = _project_asset(client, category="prop_rigid")
    aid = a["id"]
    gate["hold"] = False
    # An old failed upload, replaced since by a rejected picture: the build paints from the words.
    _version(aid, {"source": "upload"}, status="error", error="could not read it", selected=False)
    _version(aid, {"seed": 1}, status="rejected", selected=False)
    client.post(f"/api/assets/{aid}/autopilot", json={"stop_on": "never", "until_stage": "concept"})
    st = _end(client, aid)
    assert st["status"] == "done", st
    # The newest failed upload, with pictures after it that were stopped and set aside, stops the build with its words.
    p2, b = _project_asset(client, category="prop_rigid")
    bid = b["id"]
    bad = _version(bid, {"source": "upload"}, status="error", error="could not read it", selected=False)
    _version(bid, {"seed": 1}, status="rejected", error=SET_ASIDE_ERROR, selected=False)
    _version(bid, {"seed": 2}, status="rejected", error=STOPPED_ERROR, selected=False)
    client.post(f"/api/assets/{bid}/autopilot", json={"stop_on": "never", "until_stage": "concept"})
    ended = _end(client, bid)
    assert ended["status"] == "error" and ended["version_id"] == bad and "could not prepare your picture" in ended["reason"]
    assert len(_versions(client, bid, "concept")) == 3  # nothing was painted
