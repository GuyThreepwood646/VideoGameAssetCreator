"""Another program taking card memory (vgac/gpuwatch.py): the rule, the release, and keeping models through a clean-up."""

from __future__ import annotations

import asyncio

import pytest

from vgac import gpuwatch, jobs
from vgac.db import Job, session_factory
from test_card_lending import make_queue, queued_job
from test_lend_frees_memory import HoldingClient

M = gpuwatch.MB
ENGINE, GAME, DESKTOP = 10, 20, 30
NAMES = {GAME: "game.exe"}
T = jobs.IDLE_UNLOAD_SECONDS


def see(watch, engine=8000, **others):
    usage = {ENGINE: engine * M}
    usage.update({{"game": GAME, "own": DESKTOP}[k]: v * M for k, v in others.items()})
    return [(pid, name, grown // M) for pid, name, grown in watch.see(usage, {ENGINE}, NAMES.get)]


def test_a_program_that_grows_500_mb_is_told_once():
    w = gpuwatch.CardWatch()
    see(w, engine=200, game=300)
    assert see(w, game=300) == []
    assert see(w, game=799) == []
    assert see(w, game=800) == [(GAME, "game.exe", 500)]
    assert see(w, game=810) == [] and w.wanted
    assert see(w, game=350) == [] and not w.wanted


def test_a_new_program_counts_from_nothing_and_slow_growth_adds_up():
    w = gpuwatch.CardWatch()
    see(w, engine=200)
    see(w)
    assert see(w, game=250) == []
    assert see(w, game=520) == [(GAME, "game.exe", 520)]


def test_the_apps_own_processes_and_an_empty_engine_ask_for_nothing():
    w = gpuwatch.CardWatch()
    see(w)
    assert see(w, own=3000) == []
    empty = gpuwatch.CardWatch()
    see(empty, engine=200)
    assert see(empty, engine=200, game=4000) == [] and not empty.wanted
    assert see(empty, game=4000) == []   # it was there before the engine loaded


def test_an_engine_paged_out_as_the_other_program_grows_still_counts():
    w = gpuwatch.CardWatch()
    see(w)
    assert see(w, engine=600, game=6000) == [(GAME, "game.exe", 6000)]


def test_bus_ids_of_both_tools_match():
    assert gpuwatch.bus_key("00000000:01:00.0") == gpuwatch.bus_key("0000:01:00.0")


class Engine(HoldingClient):
    """Records how it was asked to unload."""

    def __init__(self, name, running=()):
        super().__init__(name, 10.0, queue={"queue_running": [[0, p] for p in running], "queue_pending": []})
        self.asked: list[bool] = []

    async def free(self, keep_ram: bool = False) -> bool:
        self.asked.append(keep_ram)
        return True


class Owner:
    def __init__(self):
        self.stopped = []

    def owned(self, name):
        return True

    def starting(self, name):
        return False

    def stop(self, name):
        self.stopped.append(name)

    def touch(self, name):
        pass

    def state(self, name):
        return "running"


@pytest.fixture
def quick(monkeypatch):
    monkeypatch.setattr(gpuwatch, "SAMPLE_SECONDS", 0.01)
    monkeypatch.setattr(jobs, "RELEASE_ESCALATE_SECONDS", 0.05)
    monkeypatch.setattr(jobs, "RELEASE_STOP_SECONDS", 0.05)


def release(q, after=None):
    async def go():
        task = asyncio.create_task(q._release_for("b", "game.exe"))
        if after is not None:
            await asyncio.sleep(0.03)
            after()
        await asyncio.wait_for(task, 5)
    asyncio.run(go())


def test_a_release_unloads_the_card_and_keeps_the_ram_cache(settings, quick):
    b = Engine("b")
    q = make_queue(settings, b=b)
    q._engine_bytes["b"] = 8000 * M
    release(q, lambda: q._engine_bytes.update(b=200 * M))
    assert b.asked == [True]


def test_memory_that_stays_is_chased_then_the_apps_engine_stopped(settings, quick):
    b = Engine("b")
    q = make_queue(settings, b=b)
    q.supervisor = Owner()
    q._engine_bytes["b"] = 8000 * M
    release(q)
    assert b.asked == [True, False] and q.supervisor.stopped == ["b"]


def test_a_running_graph_is_waited_for_and_nothing_is_stopped(settings, quick):
    b = Engine("b", running=["drawing"])
    q = make_queue(settings, b=b)
    q.supervisor = Owner()
    q._engine_bytes["b"] = 8000 * M
    release(q, lambda: b.queue.update(queue_running=[[1, "next"]]))
    assert b.asked == [True] and q.supervisor.stopped == []


def clean_up(status="running"):
    with session_factory()() as db:
        db.add(Job(instance=jobs.HOST, kind="prep.run", status=status, payload={}))
        db.commit()


def unload(q, now):
    return asyncio.run(q.unload_idle(now))


@pytest.mark.parametrize("status", ["running", "queued"])
def test_models_stay_through_a_clean_up_on_a_watched_card(settings, status):
    a, b = Engine("a"), Engine("b")
    q = make_queue(settings, a=a, b=b)
    q._engine_bytes["b"] = 8000 * M   # b is watched, a is not
    clean_up(status)
    unload(q, 0.0)
    assert unload(q, T) == ["a"] and b.asked == []


def test_a_card_another_program_wants_unloads_as_before(settings):
    b = Engine("b")
    q = make_queue(settings, b=b)
    q._engine_bytes["b"] = 8000 * M
    q.watches["b"] = gpuwatch.CardWatch(wanted={GAME: 0})
    clean_up()
    unload(q, 0.0)
    assert "b" in unload(q, T)


def test_the_setting_off_unloads_as_before(settings):
    b = Engine("b")
    q = make_queue(settings, b=b)
    q._engine_bytes["b"] = 8000 * M
    q.keep_loaded["b"] = False
    clean_up()
    unload(q, 0.0)
    assert "b" in unload(q, T)


def test_demand_releases_once_takes_back_the_early_work_and_refuses_more(settings, quick):
    b = Engine("b")
    q = make_queue(settings, b=b)

    class Machine:
        usage = {ENGINE: 8000 * M}

        def engine_pids(self, port):
            return {ENGINE}

        def memory(self):
            return {1: dict(self.usage)}

        def luid(self, bus):
            return 1

        outsider = staticmethod(NAMES.get)

    q._sampler = Machine()
    q._buses = {name: "0:01:00.0" for name in q.clients}

    async def go():
        await q.watch_once()
        lease, why = await q.lend(jobs.HOST, "warm:j1", "turnaround.run", only="b")
        assert lease is not None, why
        Machine.usage = {ENGINE: 8000 * M, GAME: 900 * M}
        await q.watch_once()
        assert lease.revoked and b.asked == []  # the request is still on its way
        task = q._releases["b"]
        await q.watch_once()
        assert q._releases["b"] is task
        await asyncio.sleep(0)
        await asyncio.sleep(0.05)
        assert b.asked[0] is True
        Machine.usage = {ENGINE: 200 * M, GAME: 900 * M}
        await q.watch_once()
        await asyncio.wait_for(task, 5)
        await lease.end()
        again, why = await q.lend(jobs.HOST, "warm:j1", "turnaround.run", only="b")
        assert again is None and "another program" in why

    asyncio.run(go())


def test_free_keeps_the_ram_cache_only_when_asked(monkeypatch):
    from vgac.comfy import ComfyClient

    monkeypatch.undo()   # conftest stubs free() out; the HTTP client below is a stand-in, so nothing is reached

    sent = []

    class Http:
        async def post(self, path, json, timeout):
            sent.append(json)

            class R:
                def raise_for_status(self):
                    pass
            return R()

    c = ComfyClient("http://127.0.0.1:1")
    c._client = lambda: Http()
    asyncio.run(c.free(keep_ram=True))
    asyncio.run(c.free())
    assert [s["free_memory"] for s in sent] == [False, True]
