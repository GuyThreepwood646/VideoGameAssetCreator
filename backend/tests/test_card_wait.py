"""A host step waiting for a free card (JobQueue.wait_for_card, face_detail.hold_card): it holds the first card that is
free now, else the first to come free, which its worker hands over between jobs ahead of its own queue. Only cards that
are on and allowed to draw pictures are ever held, so with one card available only that card is used. Queue built by
hand, no worker loops and no ComfyUI; every wait has its own time limit."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from vgac import jobs
from vgac.stages import face_detail as fd
from test_card_lending import FakeClient, queued_job
from test_host_lending import make_queue

PICTURES = fd.LEND_KIND
LIMIT = 10.0  # seconds any one test may wait


def run(coro):
    return asyncio.run(asyncio.wait_for(coro, LIMIT))


def hold(q, cards, timeout=30.0, on_tick=None, job="prep1"):
    return q.wait_for_card(jobs.HOST, job, PICTURES, cards, step="test", timeout=timeout, on_tick=on_tick)


def test_a_free_card_is_held_at_once(settings):
    q = make_queue(settings)
    lease, why = run(hold(q, ["b", "a"]))
    assert why == "" and lease.instance == "b" and lease.claimed and q.workers["b"].lent_to == "prep1"
    lease.give_back()
    assert q.workers["b"].lent_to is None and q.leases == {}


def test_the_free_card_wins_over_the_busy_first_choice(settings):
    q = make_queue(settings)
    q.workers["b"].current_job_id = "build"
    lease, _ = run(hold(q, ["b", "a"]))
    assert lease.instance == "a"
    lease.give_back()


def test_queued_work_does_not_keep_a_free_card_from_the_waiting_step(settings):
    q = make_queue(settings)
    queued_job("b", "concept.run")
    lease, _ = run(hold(q, ["b"]))
    assert lease.instance == "b"
    lease.give_back()


def test_a_busy_card_is_handed_over_by_its_worker_between_jobs_ahead_of_its_queue(settings):
    q = make_queue(settings)
    for n in ("a", "b"):
        q.workers[n].current_job_id = "build-" + n
    queued_job("b", "turnaround.run")

    async def scenario():
        waiting = asyncio.ensure_future(hold(q, ["b", "a"]))
        await asyncio.sleep(0.05)
        assert not waiting.done() and len(q.card_waiters) == 1
        q.workers["b"].current_job_id = None       # b's build ends; its worker looks for work
        assert q.handoff("b") is True              # ... and hands the card over instead of starting the queued job
        lease, why = await waiting
        assert lease.instance == "b" and why == "" and q.card_waiters == []
        assert q.handoff("a") is False             # nobody waits any more
        lease.give_back()

    run(scenario())


def test_a_card_that_is_off_or_not_allowed_pictures_is_never_held(settings):
    q = make_queue(settings)
    q.disabled.add("a")
    q.allowed_kinds["b"] = {"model"}
    lease, why = run(hold(q, ["b", "a"]))
    assert lease is None and "no graphics card" in why and q.leases == {}


def test_with_one_card_available_only_that_card_is_used(settings):
    q = make_queue(settings)
    q.disabled.add("b")
    q.workers["a"].current_job_id = "build"

    async def scenario():
        waiting = asyncio.ensure_future(hold(q, ["b", "a"]))
        await asyncio.sleep(0.05)
        q.workers["b"].current_job_id = None
        assert q.handoff("b") is False             # b is off: never handed over, even when idle
        q.workers["a"].current_job_id = None
        assert q.handoff("a") is True
        lease, _ = await waiting
        assert lease.instance == "a"
        lease.give_back()

    run(scenario())


def test_the_wait_runs_out_with_none_and_leaves_nothing_behind(settings, monkeypatch):
    monkeypatch.setattr(jobs, "CARD_WAIT_TICK_SECONDS", 0.02)
    q = make_queue(settings)
    q.workers["b"].current_job_id = "build"
    ticks = []
    lease, why = run(hold(q, ["b"], timeout=0.1, on_tick=ticks.append))
    assert lease is None and "stayed busy" in why and ticks and q.card_waiters == []


def test_a_stop_while_waiting_ends_the_wait_and_holds_nothing(settings, monkeypatch):
    monkeypatch.setattr(jobs, "CARD_WAIT_TICK_SECONDS", 0.02)
    q = make_queue(settings)
    q.workers["b"].current_job_id = "build"

    def stop(_s):
        raise jobs.JobCancelled()

    with pytest.raises(jobs.JobCancelled):
        run(hold(q, ["b"], on_tick=stop))
    assert q.card_waiters == [] and q.leases == {}


def fake_sc(settings, q, own=jobs.HOST):
    for c in q.clients.values():
        async def answers(c=c):
            return {"reachable": True}
        c.vram_summary = answers
    ctx = SimpleNamespace(instance=own, clients=q.clients, progress=lambda *a: None, check_cancelled=lambda: None)
    ctx.wait_card = lambda kind, cards, step="", timeout=30.0, on_tick=None: q.wait_for_card(
        jobs.HOST, "prep1", kind, cards, step=step, timeout=timeout, on_tick=on_tick)
    return SimpleNamespace(ctx=ctx, settings=settings, client=lambda n: q.clients[n])


def test_hold_card_gives_the_free_card_and_its_lease(settings, monkeypatch):
    q = make_queue(settings)
    monkeypatch.setattr(fd, "image_instances", lambda sc: ["b", "a"])
    q.workers["b"].current_job_id = "build"
    card, lease = run(fd.hold_card(fake_sc(settings, q), "face redraw", first="b"))
    assert card == "a" and lease.instance == "a"
    lease.give_back()


def test_hold_card_on_a_card_job_draws_on_its_own_card_without_waiting(settings, monkeypatch):
    q = make_queue(settings)
    monkeypatch.setattr(fd, "image_instances", lambda sc: ["b", "a"])
    q.workers["a"].current_job_id = "itself"
    card, lease = run(fd.hold_card(fake_sc(settings, q, own="a"), "face redraw"))
    assert card == "a" and lease is None and q.leases == {}


def test_hold_card_with_no_card_allowed(settings, monkeypatch):
    q = make_queue(settings)
    monkeypatch.setattr(fd, "image_instances", lambda sc: [])
    assert run(fd.hold_card(fake_sc(settings, q), "face redraw")) == (None, None)
