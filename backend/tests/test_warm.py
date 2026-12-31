"""The clean-up's picture work done early on the idle card (vgac/warm.py). No ComfyUI, no card."""
from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from test_card_lending import make_queue
from test_image_card_choice import _Client, _pictures, _SC
from vgac import srcproject, unshaded, warm
from vgac.db import Job, session_factory


def _sharpen(sc, files, work):
    work.mkdir(exist_ok=True)
    return asyncio.run(srcproject.upscale_sources(sc, files, work))


def test_pictures_sharpened_once_are_reused_without_a_card(settings, tmp_path):
    files = _pictures(tmp_path)
    first, _ = _sharpen(_SC(settings, tmp_path, {"a": _Client()}), files, tmp_path / "one")
    again = _SC(settings, tmp_path, {"a": _Client(up=False)})   # no engine answers: nothing may be drawn
    out, info = _sharpen(again, files, tmp_path / "two")
    assert again.used == [] and info["cached"] == 3 and info["upscaled"] == list(files) and not info.get("failed")
    assert all(out[k].read_bytes() == first[k].read_bytes() for k in files)


def test_a_changed_picture_is_sharpened_again(settings, tmp_path):
    files = _pictures(tmp_path)
    _sharpen(_SC(settings, tmp_path, {"a": _Client()}), files, tmp_path / "one")
    Image.new("RGB", (32, 32), (1, 2, 3)).save(files["v0"])
    sc = _SC(settings, tmp_path, {"a": _Client()})
    _, info = _sharpen(sc, files, tmp_path / "two")
    assert sc.used == ["a"] and info["cached"] == 2


def test_a_whole_set_of_evened_copies_is_reused(settings, tmp_path, monkeypatch):
    files = _pictures(tmp_path)
    calls = []

    async def made(sc, pictures, reference, work):
        calls.append(1)
        return {n: Path(p) for n, p in pictures.items()}, {"used": True, "seconds": {"card": 100.0, "all": 200.0}}

    monkeypatch.setattr(unshaded, "copies", made)
    sc = _SC(settings, tmp_path, {})
    asyncio.run(warm.copies(sc, files, files["v0"], tmp_path))
    out, record = asyncio.run(warm.copies(sc, files, files["v0"], tmp_path))
    assert len(calls) == 1 and record["cached"] and record["seconds"]["card"] == 0.0
    assert all(out[k].read_bytes() == files[k].read_bytes() for k in files)


def _mesh_job(status: str = "running") -> str:
    with session_factory()() as db:
        j = Job(instance="b", kind="mesh.run", status=status, payload_json="{}", message="")
        db.add(j)
        db.commit()
        return j.id


def _early_work(q, settings, monkeypatch, pictures):
    """warm.start as the 3D step calls it, on card b's job; `pictures` stands in for the drawing."""
    job_id = _mesh_job()
    monkeypatch.setattr(warm, "_pictures", pictures)
    monkeypatch.setattr(warm, "_Context", lambda ctx, *a: SimpleNamespace(ctx=ctx))
    monkeypatch.setattr(warm, "session_factory", _sessions_with_a_version())
    monkeypatch.setattr("vgac.jobs.free_ram_gb", lambda: 999.0)
    ctx = SimpleNamespace(job_id=job_id, settings=settings, clients=q.clients,
                          borrow_apart=lambda: q.lend("b", f"warm:{job_id}", "turnaround.run"))
    sc = SimpleNamespace(ctx=ctx, settings=settings, version=SimpleNamespace(id="m" * 36),
                         asset=SimpleNamespace(category="humanoid"))
    return job_id, sc


def _sessions_with_a_version():
    real = session_factory

    class _Db:
        def __init__(self):
            self.db = real()()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.db.close()

        def get(self, model, key):
            return self.db.get(model, key) if model is Job else SimpleNamespace(id=key)

    return lambda: _Db


def test_the_clean_up_waits_for_work_that_is_drawing_and_the_card_comes_back(settings, monkeypatch):
    q = make_queue(settings)
    done = []

    async def go():
        async def pictures(sc, inst, work):
            q.end_leases(job_id)   # the build job ending does not take the card from the work
            assert q.workers["a"].lent_to == f"warm:{job_id}"
            await asyncio.sleep(0.05)
            done.append(inst)

        job_id, sc = _early_work(q, settings, monkeypatch, pictures)
        warm.start(sc)
        await asyncio.sleep(0.01)
        later = SimpleNamespace(stage_version=lambda s: sc.version, progress=lambda *a: None)
        await warm.wait(later)

    asyncio.run(go())
    assert done == ["a"] and q.leases == {} and q.workers["a"].lent_to is None and not warm._running


def test_work_still_waiting_for_a_card_is_dropped_by_the_clean_up(settings, monkeypatch):
    q = make_queue(settings)

    async def go():
        held, _ = await q.lend("b", "other", "turnaround.run")

        async def pictures(sc, inst, work):
            raise AssertionError("no card was free")

        _, sc = _early_work(q, settings, monkeypatch, pictures)
        warm.start(sc)
        await asyncio.sleep(0.01)
        state = warm._running[sc.version.id]
        later = SimpleNamespace(stage_version=lambda s: sc.version, progress=lambda *a: None)
        assert await warm.wait(later) == 0.0
        await asyncio.sleep(0.01)
        assert state.task.done() and q.leases == {"a": held}

    asyncio.run(go())
    assert not warm._running


def test_a_damaged_kept_picture_is_made_again(settings, tmp_path):
    files = _pictures(tmp_path, 1)
    _sharpen(_SC(settings, tmp_path, {"a": _Client()}), files, tmp_path / "one")
    next(warm.root(_SC(settings, tmp_path, {})).glob("up_*.png")).write_bytes(b"cut short")
    sc = _SC(settings, tmp_path, {"a": _Client()})
    _, info = _sharpen(sc, files, tmp_path / "two")
    assert sc.used == ["a"] and info["upscaled"] == ["v0"] and not info.get("failed")


def test_a_waiting_step_takes_the_card_back_from_early_work(settings):
    q = make_queue(settings)

    async def go():
        lease, _ = await q.lend("b", "warm:job", "turnaround.run")
        waiting = asyncio.create_task(q.wait_for_card("host", "prep", "turnaround.run", ["a"]))
        await asyncio.sleep(0.01)
        q.recall_lent("a")
        assert lease.revoked
        await lease.end()
        q.handoff("a")
        got, _ = await waiting
        assert got is not None and got.instance == "a"

    asyncio.run(go())
