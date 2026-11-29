"""A 3D build that runs out of card memory frees the card and builds once more, then tries the other builder once,
then stops with a plain message. Any other error is raised as it is. A fake _trellis plays the outcomes in order."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from vgac.comfy import ComfyError
from vgac.stages import mesh as mesh_stage

OOM_TEXT = "torch.OutOfMemoryError: Allocation on device 0 would exceed allowed memory. Tried to allocate 2.72 GiB"


class FakeSC:
    """The parts of StageContext the recovery path uses: the card (free), progress, metrics and the version's params."""

    def __init__(self, params: dict):
        self.version = SimpleNamespace(params=dict(params))
        self.metrics: dict = {}
        self.frees = 0

    def client(self):
        return self

    async def free(self) -> bool:
        self.frees += 1
        return True

    def progress(self, *args, **kwargs) -> None:
        pass

    def set_metrics(self, **values) -> None:
        self.metrics.update(values)


def oom(text: str = OOM_TEXT) -> ComfyError:
    return ComfyError(f"prompt p failed: {text}", status={"messages": [["execution_error", {"exception_type": "torch.OutOfMemoryError",
                                                                                          "exception_message": text}]]})


@pytest.fixture
def script(monkeypatch):
    """Replaces _trellis: each call pops the next outcome (an exception to raise, or None for a build that succeeds) and
    records the builder the call was given."""
    state = {"outcomes": [], "builders": []}

    async def fake_trellis(sc, params):
        state["builders"].append(params.get("builder") or "trellis2")
        sc.version.params["builder"] = params.get("builder") or "trellis2"
        outcome = state["outcomes"].pop(0)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(mesh_stage, "_trellis", fake_trellis)
    monkeypatch.setattr(mesh_stage, "OOM_FREE_SETTLE_SECONDS", 0.0)
    return state


def go(sc: FakeSC, params: dict | None = None) -> None:
    asyncio.run(mesh_stage._trellis_with_recovery(sc, params if params is not None else dict(sc.version.params)))


def test_out_of_memory_is_recognised_from_the_engine_text():
    assert mesh_stage.is_out_of_memory(oom())
    assert mesh_stage.is_out_of_memory(oom("This model is too large to decode on this graphics card, even in the smallest pieces"))
    assert mesh_stage.is_out_of_memory(ComfyError("prompt p failed: CUDA error: out of memory"))
    bare = ComfyError("prompt p failed: whatever")
    assert not mesh_stage.is_out_of_memory(bare)
    assert not mesh_stage.is_out_of_memory(RuntimeError("out of memory"))  # only the engine's own error carries the text


def test_out_of_memory_then_a_build_after_the_free_succeeds(script):
    script["outcomes"] = [oom(), None]
    sc = FakeSC({"builder": "trellis2"})
    go(sc)
    assert script["builders"] == ["trellis2", "trellis2"]
    assert sc.frees == 1
    assert sc.metrics["oom_tries"] == [{"builder": "trellis2", "result": "out_of_memory"},
                                       {"builder": "trellis2", "result": "built_after_free"}]


def test_out_of_memory_twice_then_the_other_builder_succeeds(script):
    script["outcomes"] = [oom(), oom(), None]
    sc = FakeSC({"builder": "trellis2"})
    go(sc)
    assert script["builders"] == ["trellis2", "trellis2", "pixal3d"]
    assert sc.frees == 2
    assert sc.metrics["oom_tries"][-1] == {"builder": "pixal3d", "result": "built_with_other_builder"}


def test_the_other_builder_of_pixal3d_is_trellis(script):
    script["outcomes"] = [oom(), oom(), None]
    sc = FakeSC({"builder": "pixal3d"})
    go(sc)
    assert script["builders"] == ["pixal3d", "pixal3d", "trellis2"]


def test_every_try_out_of_memory_stops_with_the_plain_message(script):
    script["outcomes"] = [oom(), oom(), oom()]
    sc = FakeSC({"builder": "trellis2"})
    with pytest.raises(RuntimeError) as err:
        go(sc)
    assert str(err.value) == mesh_stage.TOO_COMPLEX_MESSAGE
    assert "Traceback" not in str(err.value) and "loose pieces" in str(err.value)
    assert len(script["builders"]) == 3 and sc.frees == 2
    assert [t["result"] for t in sc.metrics["oom_tries"]] == ["out_of_memory", "out_of_memory_again", "out_of_memory"]


def test_an_other_builder_that_cannot_run_gives_the_plain_message(script):
    script["outcomes"] = [oom(), oom(), FileNotFoundError("model files missing")]
    sc = FakeSC({"builder": "trellis2"})
    with pytest.raises(RuntimeError) as err:
        go(sc)
    assert str(err.value) == mesh_stage.TOO_COMPLEX_MESSAGE
    assert sc.metrics["oom_tries"][-1]["result"].startswith("unavailable: model files missing")


def test_a_build_that_succeeds_first_time_is_not_touched(script):
    script["outcomes"] = [None]
    sc = FakeSC({"builder": "trellis2"})
    go(sc)
    assert script["builders"] == ["trellis2"]
    assert sc.frees == 0 and "oom_tries" not in sc.metrics


def test_a_non_memory_error_is_not_retried(script):
    script["outcomes"] = [ComfyError("prompt p failed: node 12 gave a bad mesh")]
    sc = FakeSC({"builder": "trellis2"})
    with pytest.raises(ComfyError, match="bad mesh"):
        go(sc)
    assert script["builders"] == ["trellis2"] and sc.frees == 0


def test_a_non_memory_error_after_the_free_is_raised_as_it_is(script):
    script["outcomes"] = [oom(), ComfyError("prompt p failed: some other fault")]
    sc = FakeSC({"builder": "trellis2"})
    with pytest.raises(ComfyError, match="some other fault"):
        go(sc)
    assert script["builders"] == ["trellis2", "trellis2"] and sc.frees == 1


def test_a_version_naming_no_builder_retries_with_the_builder_that_ran(monkeypatch):
    """A version that names no builder takes the category's default (here Pixal3D): the other builder is then TRELLIS.2,
    not Pixal3D again."""
    outcomes = [oom(), oom(), None]
    builders: list[str] = []

    async def fake_trellis(sc, params):
        used = params.get("builder") or "pixal3d"  # the category default, recorded by _trellis before it draws
        sc.version.params["builder"] = used
        builders.append(used)
        outcome = outcomes.pop(0)
        if outcome is not None:
            raise outcome

    monkeypatch.setattr(mesh_stage, "_trellis", fake_trellis)
    monkeypatch.setattr(mesh_stage, "OOM_FREE_SETTLE_SECONDS", 0.0)
    sc = FakeSC({})
    go(sc)
    assert builders == ["pixal3d", "pixal3d", "trellis2"]
