"""Edges of starting and stopping a graphics engine (instances.py, jobs.py): a card turned off or a Stop that arrives
while a start is still asking its first question, a Start pressed while a given-up start is ending, and an engine held
back. All processes and ComfyUI answers are fakes."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest

from vgac import comfy, jobs
from vgac.instances import StartAborted, Supervisor

# the fixtures and helpers of the engine tests
from tests.test_instances import (FakeClient, HeldOps, StubOps, _asset, _gpu, _job, _limited, _scripted,  # noqa: F401
                                  client, settings_path, wait_for, world)


# --- a start given up, then asked for again --------------------------------------------------------------------------


def _give_up_then_ask_again(sup: Supervisor, ops: HeldOps, card_on: bool):
    """Start card a, give the start up while its look is held, ask for a start again, and give both outcomes."""
    out: dict[str, BaseException | None] = {}

    async def go():
        first = asyncio.ensure_future(sup.ensure_running("a"))
        end = time.monotonic() + 10
        while not ops.inside.is_set() and time.monotonic() < end:
            await asyncio.sleep(0.001)
        sup.abort_start("a")
        sup.off = lambda n: not card_on
        second = asyncio.ensure_future(sup.ensure_running("a"))
        await asyncio.sleep(0.05)
        assert not second.done()  # it waits for the ended start, it does not share that start's answer
        ops.let_go.set()
        out["first"], out["second"] = await asyncio.gather(first, second, return_exceptions=True)

    _limited(go())
    return out["first"], out["second"]


def test_a_start_asked_for_while_a_given_up_start_ends_is_made_afresh(settings, tmp_path):
    ops = HeldOps("find")
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(up_after=4), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    first, second = _give_up_then_ask_again(sup, ops, card_on=True)
    assert isinstance(first, StartAborted) and second is None
    assert len(ops.spawned) == 1 and sup.state("a") == "running"


def test_a_start_asked_for_while_a_given_up_start_ends_is_refused_when_the_card_is_off(settings, tmp_path):
    ops = HeldOps("find")
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    first, second = _give_up_then_ask_again(sup, ops, card_on=False)
    assert isinstance(first, StartAborted) and isinstance(second, StartAborted)
    assert ops.spawned == [] and sup.state("a") == "stopped"


# --- a card turned off before its start has begun --------------------------------------------------------------------


def test_a_card_that_is_off_when_the_launch_comes_is_not_started(settings, tmp_path):
    """The card goes off during the first question, before any start exists to give up; the start still must not launch."""
    ops = StubOps()
    off = {"now": False}

    class TurnsOffWhileAsked(FakeClient):
        async def cached_vram_summary(self, max_age: float = 5.0):
            off["now"] = True
            return await super().cached_vram_summary(max_age)

    sup = Supervisor(_scripted(settings, tmp_path), {"a": TurnsOffWhileAsked(), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    sup.off = lambda n: off["now"]
    with pytest.raises(StartAborted):
        _limited(sup.ensure_running("a"))
    assert ops.spawned == [] and sup.state("a") == "stopped"


def test_an_engine_held_back_is_not_started_until_released(settings, tmp_path):
    ops = StubOps()
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    with sup.hold(["a"]):
        with pytest.raises(StartAborted):
            _limited(sup.ensure_running("a"))
        assert ops.spawned == []
    _limited(sup.ensure_running("a"))
    assert len(ops.spawned) == 1


# --- the queue's use of it ---------------------------------------------------------------------------------------------


@pytest.fixture
def slow_question(world, monkeypatch):
    """The question "does it answer?" stays open for 0.6 s; `asked` counts the questions."""
    asked = {"n": 0}

    async def vram_summary(self):
        asked["n"] += 1
        await asyncio.sleep(0.6)
        return {"reachable": bool(world["up"].get(self.name)), "devices": []}

    monkeypatch.setattr(comfy.ComfyClient, "vram_summary", vram_summary)
    return asked


def test_a_card_turned_off_while_a_job_asks_whether_it_answers_is_not_started(client, world, slow_question):
    ops = world["ops"]
    client.put("/api/gpus/a", json={"enabled": False})
    a = _asset(client)
    before = slow_question["n"]
    out = client.post(f"/api/assets/{a['id']}/stages/concept/run", json={}).json()
    wait_for(lambda: slow_question["n"] > before, what="the first question")
    client.put("/api/gpus/b", json={"enabled": False})
    time.sleep(2.0)
    assert ops.spawned == [] and _job(client, out["job"]["id"])["status"] == "queued"
    assert _gpu(client, "b")["state"] == "off" and not _gpu(client, "b")["owned"]


def test_stop_while_the_engine_is_about_to_be_started_ends_the_start(client, world, slow_question):
    ops = world["ops"]

    def _starting() -> bool:
        return jobs.active_queue().supervisor.starting("b")

    before = slow_question["n"]
    # the answer to Start waits for the engine's state, which waits for the question: send it from a thread
    pressed = threading.Thread(target=lambda: client.post("/api/gpus/b/start"))
    pressed.start()
    wait_for(lambda: slow_question["n"] > before and _starting(), what="the start to ask its first question")
    r = client.post("/api/gpus/b/stop")
    pressed.join(10)
    assert r.status_code == 200, r.text
    time.sleep(1.5)
    assert ops.spawned == [] and _gpu(client, "b")["state"] == "stopped"
