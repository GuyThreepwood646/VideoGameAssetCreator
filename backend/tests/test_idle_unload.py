"""A card with no work for IDLE_UNLOAD_SECONDS has its engine unload its models once (JobQueue.unload_idle), so the
app does not hold the card's memory from other programs while nothing is pending."""

from __future__ import annotations

import asyncio

from vgac import jobs
from test_card_lending import make_queue, queued_job
from test_lend_frees_memory import HoldingClient, running_job  # noqa: F401

T = jobs.IDLE_UNLOAD_SECONDS


def run(q, now):
    return asyncio.run(q.unload_idle(now))


def test_an_idle_card_unloads_once_after_the_wait(settings):
    a, b = HoldingClient("a", 10.0), HoldingClient("b", 10.0)
    q = make_queue(settings, a=a, b=b)
    assert run(q, 0.0) == []
    assert run(q, T - 1) == []
    assert sorted(run(q, T)) == ["a", "b"] and a.frees == b.frees == 1
    assert run(q, T * 5) == [] and a.frees == 1  # not again until it has had work


def test_queued_or_running_work_keeps_the_models(settings):
    a, b = HoldingClient("a", 10.0), HoldingClient("b", 10.0)
    q = make_queue(settings, a=a, b=b)
    queued_job("a")
    q.workers["b"].current_job_id = running_job("b")
    run(q, 0.0)
    assert run(q, T * 2) == [] and a.frees == b.frees == 0


def test_work_starts_the_wait_over_and_allows_another_unload(settings):
    b = HoldingClient("b", 10.0)
    q = make_queue(settings, b=b)
    run(q, 0.0)
    assert "b" in run(q, T)
    q.workers["b"].current_job_id = "j"
    run(q, T + 10)
    q.workers["b"].current_job_id = None
    assert "b" not in run(q, T + 20)
    assert "b" in run(q, 2 * T + 20) and b.frees == 2


def test_another_senders_prompt_or_a_card_that_is_off_is_left_alone(settings):
    a = HoldingClient("a", 10.0, queue={"queue_running": [[0, "other"]], "queue_pending": []})
    b = HoldingClient("b", 10.0)
    q = make_queue(settings, a=a, b=b)
    q.disabled.add("b")
    run(q, 0.0)
    assert run(q, T) == [] and a.frees == b.frees == 0
    a.queue = {"queue_running": [], "queue_pending": []}
    assert run(q, T + 15) == ["a"]


def test_an_engine_that_does_not_answer_is_skipped(settings):
    class Down(HoldingClient):
        async def queue_state(self):
            raise ConnectionError("down")
    a = Down("a", 10.0)
    q = make_queue(settings, a=a)
    run(q, 0.0)
    assert "a" not in run(q, T) and a.frees == 0
