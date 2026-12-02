"""PL-290: deleting an asset or project while work is going on is refused (or stops the work first), and library
files are replaced in one step so a reader never sees half of one."""

from __future__ import annotations

import functools
import os
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from vgac import assetdelete, atomicfile, autopilot, library
from vgac.db import Asset, Job, Version, session_factory


@pytest.fixture
def client(settings):
    from vgac.main import app

    with TestClient(app) as c:
        yield c


def _make(client):
    p = client.post("/api/projects", json={"name": "p"}).json()
    a = client.post(f"/api/projects/{p['id']}/assets", json={"name": "a", "category": "prop_articulated", "style_preset": "painted", "prompt": "x"}).json()
    folder = library.asset_dir(p["id"], a["id"])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "keep.txt").write_text("x")
    return p, a, folder


def _busy_job(a, status):
    with session_factory()() as db:
        db.add(Job(instance="b", kind="concept.run", asset_id=a["id"], status=status, payload_json="{}", message=""))
        db.commit()


def _autopilot_running(a):
    with session_factory()() as db:
        db.get(Asset, a["id"]).autopilot = {**autopilot.default_state(), "status": "running"}
        db.commit()


def _detail(r):
    return r.json()["detail"]


def _finish_jobs_soon(delay: float):
    """Stands in for running steps unwinding after they were told to stop."""
    def run():
        time.sleep(delay)
        with session_factory()() as db:
            for j in db.scalars(select(Job)).all():
                if j.status in ("queued", "running"):
                    j.status = "cancelled"
            db.commit()
    t = threading.Thread(target=run)
    t.start()
    return t


@pytest.mark.parametrize("status", ["queued", "running"])
def test_delete_refused_while_a_job_is_busy(client, status):
    p, a, folder = _make(client)
    _busy_job(a, status)
    r = client.delete(f"/api/assets/{a['id']}")
    d = _detail(r)
    assert r.status_code == 409 and d["still_stopping"] is False and "still working" in d["message"]
    assert d["busy"][0]["asset_id"] == a["id"] and d["busy"][0]["steps"][0]["status"] == status
    r = client.delete(f"/api/projects/{p['id']}")
    assert r.status_code == 409 and _detail(r)["busy"][0]["asset_name"] == "a"
    assert (folder / "keep.txt").is_file()
    assert client.get(f"/api/assets/{a['id']}").status_code == 200
    assert client.get(f"/api/projects/{p['id']}").status_code == 200


def test_delete_refused_while_a_version_is_busy_and_allowed_once_finished(client):
    p, a, folder = _make(client)
    with session_factory()() as db:
        v = Version(asset_id=a["id"], stage="concept", status="running")
        db.add(v)
        db.commit()
        vid = v.id
    r = client.delete(f"/api/assets/{a['id']}")
    assert r.status_code == 409 and _detail(r)["busy"][0]["steps"][0]["stage"] == "concept"
    assert (folder / "keep.txt").is_file()
    with session_factory()() as db:
        db.get(Version, vid).status = "done"
        db.commit()
    assert client.delete(f"/api/assets/{a['id']}").status_code == 200
    assert not folder.exists()
    assert client.delete(f"/api/projects/{p['id']}").status_code == 200


def test_delete_refused_while_the_autopilot_runs(client):
    p, a, folder = _make(client)
    _autopilot_running(a)
    r = client.delete(f"/api/assets/{a['id']}")
    assert r.status_code == 409 and _detail(r)["busy"][0]["steps"][0]["status"] == "autopilot"
    assert folder.exists()


def test_stop_and_delete_waits_for_running_steps_then_deletes(client, monkeypatch):
    p, a, folder = _make(client)
    _busy_job(a, "running")
    monkeypatch.setattr(assetdelete, "stop_now", lambda ids: [])   # no queue in this test; the step ends by itself
    t = _finish_jobs_soon(0.6)
    r = client.delete(f"/api/assets/{a['id']}?stop=true")
    t.join()
    assert r.status_code == 200 and not folder.exists()
    assert client.get(f"/api/assets/{a['id']}").status_code == 404


def test_stop_and_delete_of_queued_work_and_the_autopilot(client):
    """Autopilot.stop is the real one here; the queue is not running in this test, so its cancel is stood in for."""
    p, a, folder = _make(client)
    _busy_job(a, "queued")
    _autopilot_running(a)
    t = _finish_jobs_soon(0.3)
    r = client.delete(f"/api/projects/{p['id']}?stop=true")
    t.join()
    assert r.status_code == 200 and not folder.exists()
    with session_factory()() as db:
        assert db.get(Asset, a["id"]) is None


def test_stop_and_delete_gives_up_at_the_limit(client, monkeypatch):
    p, a, folder = _make(client)
    _busy_job(a, "running")
    monkeypatch.setattr(assetdelete, "stop_now", lambda ids: [])
    monkeypatch.setattr(assetdelete, "wait_until_idle", functools.partial(assetdelete.wait_until_idle, limit=0.5, poll=0.05))
    r = client.delete(f"/api/assets/{a['id']}?stop=true")
    d = _detail(r)
    assert r.status_code == 409 and d["still_stopping"] is True and "still stopping" in d["message"]
    assert folder.exists() and client.get(f"/api/assets/{a['id']}").status_code == 200


def test_planted_fault_no_wait_before_the_delete(client, monkeypatch):
    """With the wait skipped the final check under the lock still refuses to delete running work; this is the test
    that fails if that check is taken out as well."""
    p, a, folder = _make(client)
    _busy_job(a, "running")
    monkeypatch.setattr(assetdelete, "stop_now", lambda ids: [])
    monkeypatch.setattr(assetdelete, "wait_until_idle", lambda ids, **k: True)   # the fault: no real wait
    r = client.delete(f"/api/assets/{a['id']}?stop=true")
    assert r.status_code == 409 and folder.exists()


def test_planted_fault_guard_removed_is_caught(client, monkeypatch):
    """With both checks taken out the delete goes through on a running step, which the tests above forbid."""
    def remove_now(ids, what, remove):
        with session_factory()() as db:
            remove(db)

    monkeypatch.setattr(assetdelete, "refuse_if_busy", lambda *a, **k: None)
    monkeypatch.setattr(assetdelete, "delete_when_idle", remove_now)
    p, a, folder = _make(client)
    _busy_job(a, "running")
    assert client.delete(f"/api/assets/{a['id']}").status_code == 200   # the fault: with the guard this is 409


def test_a_job_queued_between_the_check_and_the_delete_is_refused(client):
    """The delete holds the queue's lock from its last check to the commit, so a job queued meanwhile waits and then
    finds the asset gone."""
    from vgac.jobs import JobQueue
    from vgac.pipeline import Conflict

    p, a, folder = _make(client)
    q = JobQueue.__new__(JobQueue)
    q.instances = lambda: ["b"]
    seen: dict = {}

    def queue_one():
        try:
            q.submit("b", "concept.run", a["id"], None, {})
            seen["r"] = "queued"
        except Conflict:
            seen["r"] = "refused"

    def remove(db):
        t = threading.Thread(target=queue_one)
        t.start()
        time.sleep(0.3)
        assert "r" not in seen          # held back by the lock while the delete is in progress
        db.delete(db.get(Asset, a["id"]))
        db.commit()
        seen["t"] = t

    assetdelete.delete_when_idle([a["id"]], "asset", remove)
    seen["t"].join()
    assert seen["r"] == "refused"
    with session_factory()() as db:
        assert db.scalar(select(func.count(Job.id)).where(Job.asset_id == a["id"])) == 0


def test_stop_project_stops_every_busy_asset(client, monkeypatch):
    p, a, folder = _make(client)
    _autopilot_running(a)
    r = client.post(f"/api/projects/{p['id']}/stop")
    assert r.status_code == 200 and r.json()["assets"] == [a["id"]]
    with session_factory()() as db:
        assert db.get(Asset, a["id"]).autopilot["status"] == "paused"
    assert client.delete(f"/api/assets/{a['id']}").status_code == 200


def test_reader_never_sees_a_partial_file(tmp_path: Path):
    dest = tmp_path / "model.glb"
    old, new = b"O" * 400_000, b"N" * 400_000
    dest.write_bytes(old)
    stop = threading.Event()
    seen: set[bytes] = set()

    def reader():
        while not stop.is_set():
            data = dest.read_bytes()
            seen.add(data if len(data) != len(old) or len(set(data)) > 1 else data[:1])

    t = threading.Thread(target=reader)
    t.start()
    try:
        with atomicfile.atomic_path(dest) as tmp:
            assert tmp.name.endswith(".partial") and not tmp.name.endswith(".glb")
            for i in range(0, len(new), 40_000):    # a slow writer: the file grows in pieces
                with tmp.open("ab") as f:
                    f.write(new[i:i + 40_000])
                time.sleep(0.05)
            assert dest.read_bytes() == old         # still the old file before the swap
        time.sleep(0.1)
    finally:
        stop.set()
        t.join()
    assert dest.read_bytes() == new
    assert seen <= {b"O", b"N"}, "a reader saw a partial file"
    assert [p.name for p in tmp_path.iterdir()] == ["model.glb"]


def test_failed_write_leaves_old_file_and_no_leftover(tmp_path: Path):
    dest = tmp_path / "a.png"
    dest.write_bytes(b"old")
    with pytest.raises(RuntimeError):
        with atomicfile.atomic_path(dest) as tmp:
            tmp.write_bytes(b"half")
            raise RuntimeError("boom")
    assert dest.read_bytes() == b"old" and [p.name for p in tmp_path.iterdir()] == ["a.png"]
    atomicfile.write_bytes_atomic(tmp_path / "sub" / "b.bin", b"z")
    assert (tmp_path / "sub" / "b.bin").read_bytes() == b"z"


@pytest.mark.skipif(os.name != "nt", reason="only Windows refuses to replace a file that is open")
def test_replace_retries_while_a_reader_holds_the_file_then_gives_up(tmp_path: Path, monkeypatch):
    dest = tmp_path / "held.glb"
    dest.write_bytes(b"old")
    monkeypatch.setattr(atomicfile, "REPLACE_WAIT", 0.05)
    held = dest.open("rb")
    threading.Timer(0.3, held.close).start()          # the reader lets go after a moment: the retry succeeds
    atomicfile.write_bytes_atomic(dest, b"new")
    assert dest.read_bytes() == b"new"
    held = dest.open("rb")                            # a reader that never lets go: a clear error, old file kept
    try:
        with pytest.raises(atomicfile.FileInUse) as e:
            atomicfile.write_bytes_atomic(dest, b"newer")
        assert "open in another program" in str(e.value)
    finally:
        held.close()
    assert dest.read_bytes() == b"new" and [p.name for p in tmp_path.iterdir()] == ["held.glb"]


def test_busy_lists_are_read_without_deleting_anything(client):
    p, a, folder = _make(client)
    assert client.get(f"/api/assets/{a['id']}/busy").json() == {"busy": []}
    assert client.get(f"/api/projects/{p['id']}/busy").json() == {"busy": []}
    _busy_job(a, "queued")
    d = client.get(f"/api/assets/{a['id']}/busy").json()["busy"]
    assert d[0]["asset_id"] == a["id"] and d[0]["category"] == "prop_articulated" and d[0]["steps"][0]["status"] == "queued"
    assert "label" not in d[0]["steps"][0]
    assert client.get(f"/api/projects/{p['id']}/busy").json()["busy"][0]["asset_name"] == "a"
    assert folder.exists() and client.get("/api/assets/nope/busy").status_code == 404
