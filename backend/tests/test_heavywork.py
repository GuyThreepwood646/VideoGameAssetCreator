"""The shared limit on heavy processor work (vgac/heavywork.py)."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

from vgac import heavywork, tools
from vgac.jobs import JobCancelled

LIMIT = 10.0  # seconds any wait on the limiter may take in a test: a broken lock must fail, not hang the suite


class FakeJob:
    """The parts of JobContext the limiter uses: settings, progress and the cancel check."""

    def __init__(self, slots: int = 2) -> None:
        self.settings = SimpleNamespace(heavy_work_slots=slots)
        self.messages: list[str] = []
        self.cancelled = False

    def progress(self, fraction: float | None = None, message: str | None = None) -> None:
        if message:
            self.messages.append(message)

    def check_cancelled(self) -> None:
        if self.cancelled:
            raise JobCancelled()


@pytest.fixture(autouse=True)
def fresh_limiter(monkeypatch: pytest.MonkeyPatch) -> Any:
    lim = heavywork._Limiter()
    monkeypatch.setattr(heavywork, "_limiter", lim)
    monkeypatch.setattr(heavywork, "POLL_SECONDS", 0.02)
    yield lim
    assert lim.running == 0   # no test leaves a slot taken


def run(coro: Any) -> Any:
    async def limited() -> Any:
        return await asyncio.wait_for(coro, LIMIT)
    return asyncio.run(limited())


async def peak_of(n_tasks: int, slots: int) -> int:
    """The most tasks inside heavy work at once when n_tasks all try."""
    inside = 0
    peak = 0

    async def one(job: FakeJob) -> None:
        nonlocal inside, peak
        heavywork.bind(job)
        async with heavywork.aheavy():
            inside += 1
            peak = max(peak, inside)
            await asyncio.sleep(0.05)
            inside -= 1

    await asyncio.gather(*[asyncio.create_task(one(FakeJob(slots))) for _ in range(n_tasks)])
    return peak


def test_slots_are_honoured() -> None:
    assert run(peak_of(6, 2)) == 2
    assert run(peak_of(4, 1)) == 1
    assert run(peak_of(3, 5)) == 3


def test_nested_use_by_the_same_job_does_not_take_a_second_slot(fresh_limiter: Any) -> None:
    def in_thread_inside() -> int:
        with heavywork.heavy():
            return fresh_limiter.running

    async def go() -> None:
        heavywork.bind(FakeJob(1))
        async with heavywork.aheavy():
            assert fresh_limiter.running == 1
            async with heavywork.aheavy():
                assert fresh_limiter.running == 1
                with heavywork.heavy():
                    assert fresh_limiter.running == 1
            # a thread started inside the slot inherits it too
            assert await asyncio.to_thread(in_thread_inside) == 1
        assert fresh_limiter.running == 0
        # and the single slot is free again afterwards
        async with heavywork.aheavy():
            assert fresh_limiter.running == 1

    run(go())


def test_to_thread_lets_the_function_use_heavy_again(fresh_limiter: Any) -> None:
    def inner() -> int:
        with heavywork.heavy():
            return fresh_limiter.running

    async def go() -> int:
        heavywork.bind(FakeJob(1))
        return await heavywork.to_thread(inner)

    assert run(go()) == 1


def test_slot_is_released_on_exception(fresh_limiter: Any) -> None:
    def fail() -> None:
        raise ValueError("boom")

    async def go() -> None:
        heavywork.bind(FakeJob(1))
        with pytest.raises(ValueError):
            async with heavywork.aheavy():
                raise ValueError("boom")
        assert fresh_limiter.running == 0
        with pytest.raises(ValueError):
            await heavywork.to_thread(fail)
        assert fresh_limiter.running == 0

    run(go())

    heavywork.bind(FakeJob(1))
    with pytest.raises(ValueError):
        with heavywork.heavy():
            fail()
    assert fresh_limiter.running == 0


def test_cancelled_waiter_takes_no_slot_and_frees_the_one_it_held(fresh_limiter: Any) -> None:
    async def go() -> None:
        holding = asyncio.Event()
        let_go = asyncio.Event()

        async def hold() -> None:
            heavywork.bind(FakeJob(1))
            async with heavywork.aheavy():
                holding.set()
                await let_go.wait()

        async def wait_for_slot() -> None:
            heavywork.bind(FakeJob(1))
            async with heavywork.aheavy():
                raise AssertionError("must not get a slot")

        h = asyncio.create_task(hold())
        await holding.wait()
        w = asyncio.create_task(wait_for_slot())
        await asyncio.sleep(0.1)
        w.cancel()
        with pytest.raises(asyncio.CancelledError):
            await w
        assert fresh_limiter.running == 1          # only the holder's slot
        let_go.set()
        await h
        assert fresh_limiter.running == 0
        async with heavywork.aheavy():             # and the slot is usable
            assert fresh_limiter.running == 1

    run(go())


def test_cancelled_while_holding_gives_the_slot_back(fresh_limiter: Any) -> None:
    async def go() -> None:
        inside = asyncio.Event()

        async def hold() -> None:
            heavywork.bind(FakeJob(1))
            async with heavywork.aheavy():
                inside.set()
                await asyncio.sleep(60)

        h = asyncio.create_task(hold())
        await inside.wait()
        h.cancel()
        with pytest.raises(asyncio.CancelledError):
            await h
        assert fresh_limiter.running == 0

    run(go())


def test_stopped_job_ends_its_wait_with_job_cancelled(fresh_limiter: Any) -> None:
    async def go() -> None:
        holding = asyncio.Event()
        let_go = asyncio.Event()
        stopped = FakeJob(1)

        async def hold() -> None:
            heavywork.bind(FakeJob(1))
            async with heavywork.aheavy():
                holding.set()
                await let_go.wait()

        async def waiting() -> None:
            heavywork.bind(stopped)
            async with heavywork.aheavy():
                raise AssertionError("must not get a slot")

        h = asyncio.create_task(hold())
        await holding.wait()
        w = asyncio.create_task(waiting())
        await asyncio.sleep(0.1)
        stopped.cancelled = True
        with pytest.raises(JobCancelled):
            await w
        assert fresh_limiter.running == 1
        let_go.set()
        await h

    run(go())


def test_thread_and_async_callers_share_the_limit(fresh_limiter: Any) -> None:
    lock = threading.Lock()
    inside = 0
    peak = 0

    def enter_leave() -> None:
        nonlocal inside, peak
        with lock:
            inside += 1
            peak = max(peak, inside)
        time.sleep(0.05)
        with lock:
            inside -= 1

    def thread_work() -> None:
        with heavywork.heavy():
            enter_leave()

    async def async_work() -> None:
        async with heavywork.aheavy():
            enter_leave()

    async def go() -> None:
        heavywork.bind(FakeJob(2))
        tasks = []
        for _ in range(3):
            tasks.append(asyncio.create_task(asyncio.to_thread(thread_work)))
            tasks.append(asyncio.create_task(async_work()))
        await asyncio.gather(*tasks)

    run(go())
    assert peak == 2


async def _wait_behind(slots: int) -> list[str]:
    """Fill every slot with other jobs, let one more job wait a moment, free them, and return what the waiter said."""
    let_go = asyncio.Event()
    waiter = FakeJob(slots)

    async def hold() -> None:
        heavywork.bind(FakeJob(slots))
        async with heavywork.aheavy():
            await let_go.wait()

    async def wait_my_turn() -> None:
        heavywork.bind(waiter)
        async with heavywork.aheavy():
            pass

    holders = [asyncio.create_task(hold()) for _ in range(slots)]
    while heavywork.running() < slots:
        await asyncio.sleep(0.01)
    w = asyncio.create_task(wait_my_turn())
    await asyncio.sleep(0.1)
    seen = list(waiter.messages)
    let_go.set()
    await w
    await asyncio.gather(*holders)
    return seen


def test_waiting_message_says_how_many_others_are_running() -> None:
    assert run(_wait_behind(2)) == ["Waiting for the computer: 2 other heavy steps are running"]
    assert run(_wait_behind(1)) == ["Waiting for the computer: 1 other heavy step is running"]


def test_no_message_when_a_slot_is_free() -> None:
    async def go() -> None:
        job = FakeJob(2)
        heavywork.bind(job)
        async with heavywork.aheavy():
            pass
        assert job.messages == []

    run(go())


def test_run_process_takes_a_slot(fresh_limiter: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    real = tools._run_process

    def spy(*a: Any, **k: Any) -> str:
        seen.append(fresh_limiter.running)
        return real(*a, **k)

    monkeypatch.setattr(tools, "_run_process", spy)

    async def go() -> str:
        heavywork.bind(FakeJob(1))
        return await asyncio.to_thread(tools.run_process, [sys.executable, "-c", "print('ok')"])

    assert "ok" in run(go())
    assert seen == [1]
