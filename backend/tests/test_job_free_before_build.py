"""A 3D model build (mesh.*) that follows another step on a card starts from a card whose engine has let go of the
models that step left loaded (jobs.free_before_build). Not after another 3D build on the same card, and the engine
is asked only when it has no prompt running or waiting."""

from __future__ import annotations

import asyncio
from typing import Any

from vgac import jobs


class FakeEngine:
    def __init__(self, queue: dict[str, Any] | None = None, fail: bool = False):
        self.queue = {"queue_running": [], "queue_pending": []} if queue is None else queue
        self.fail = fail
        self.frees = 0

    async def queue_state(self) -> dict[str, Any]:
        if self.fail:
            raise ConnectionError("engine down")
        return self.queue

    async def free(self) -> bool:
        self.frees += 1
        return True


def run(eng: FakeEngine, kind: str, previous: str | None) -> bool:
    return asyncio.run(jobs.free_before_build(eng, kind, previous))


def test_a_3d_build_after_another_step_lets_the_engine_go():
    eng = FakeEngine()
    assert run(eng, "mesh.run", "turnaround.run") is True
    assert eng.frees == 1


def test_the_first_3d_build_on_a_card_lets_the_engine_go():
    eng = FakeEngine()
    assert run(eng, "mesh.run", None) is True
    assert eng.frees == 1


def test_a_3d_build_after_a_3d_build_does_not_free():
    eng = FakeEngine()
    assert run(eng, "mesh.run", "mesh.run") is False
    assert eng.frees == 0


class FullEngine(FakeEngine):
    """An idle engine whose card reports the given free memory (vram_summary, as ComfyUI's /system_stats gives it)."""

    def __init__(self, free_gb: float):
        super().__init__()
        self.free_gb = free_gb

    async def vram_summary(self) -> dict[str, Any]:
        return {"devices": [{"vram_free": int(self.free_gb * jobs.GB)}]}


def test_a_3d_build_after_a_3d_build_frees_a_card_that_is_nearly_full():
    eng = FullEngine(free_gb=0.5)
    assert run(eng, "mesh.run", "mesh.run") is True
    assert eng.frees == 1


def test_a_3d_build_after_a_3d_build_keeps_a_card_with_room():
    eng = FullEngine(free_gb=6.0)
    assert run(eng, "mesh.run", "mesh.run") is False
    assert eng.frees == 0


def test_other_kinds_leave_the_models_alone():
    eng = FakeEngine()
    assert run(eng, "turnaround.run", "concept.run") is False
    assert run(eng, "concept.run", "mesh.run") is False
    assert eng.frees == 0


def test_a_busy_engine_is_not_disturbed():
    running = FakeEngine(queue={"queue_running": [["prompt"]], "queue_pending": []})
    waiting = FakeEngine(queue={"queue_running": [], "queue_pending": [["prompt"]]})
    assert run(running, "mesh.run", "turnaround.run") is False
    assert run(waiting, "mesh.run", "turnaround.run") is False
    assert running.frees == 0 and waiting.frees == 0


def test_an_unreachable_engine_is_left_as_it_is():
    eng = FakeEngine(fail=True)
    assert run(eng, "mesh.run", "turnaround.run") is False
    assert eng.frees == 0
