"""A Stop ends the finder subprocesses and the collider build at once, also one that comes before the process is
registered, and nothing is written after it."""
from __future__ import annotations

import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from vgac import colliders, glow, hair_outline, item_suggest, signkeep, tools
from vgac.jobs import JobCancelled, JobContext

SLEEPER = [sys.executable, "-c", "import time; time.sleep(120)"]


def make_ctx() -> JobContext:
    return JobContext(job_id="j", instance="host", payload={}, settings=None, clients={}, _progress_cb=lambda f, m: None)


@pytest.fixture
def sleepers(monkeypatch):
    """Every process the code starts is a long sleep; the started ones are collected."""
    started: list[subprocess.Popen] = []
    real = subprocess.Popen

    def fake(cmd, *a, **k):
        p = real(SLEEPER, *a, **k)
        started.append(p)
        return p

    monkeypatch.setattr(subprocess, "Popen", fake)
    monkeypatch.setattr(item_suggest, "installed", lambda s: True)
    monkeypatch.setattr(item_suggest, "finder_python", lambda s: sys.executable)
    monkeypatch.setattr(item_suggest, "finder_models", lambda s: "models")
    yield started
    for p in started:
        if p.poll() is None:
            p.kill()
        p.wait()


def stop_soon(ctx: JobContext, started: list, delay: float = 0.6) -> threading.Thread:
    def go() -> None:
        deadline = time.time() + 20
        while not started and time.time() < deadline:
            time.sleep(0.02)
        time.sleep(delay)
        ctx.cancelled = True
        for p in list(ctx.processes):
            p.kill()
    t = threading.Thread(target=go)
    t.start()
    return t


def finder_calls(tmp_path: Path, ctx: JobContext) -> dict:
    img = np.zeros((8, 8, 3), dtype=np.float32)
    (tmp_path / "p.png").write_bytes(b"")
    return {
        "glow": lambda: glow._run_finder(None, [img], tmp_path / "g", True, True, ctx),
        "sign": lambda: signkeep.finder_masks(None, [img], tmp_path / "s", None, ctx),
    }


@pytest.mark.parametrize("kind", ["glow", "sign"])
def test_stop_ends_the_running_finder(tmp_path, sleepers, kind):
    ctx = make_ctx()
    t = stop_soon(ctx, sleepers)
    t0 = time.time()
    with pytest.raises(JobCancelled):
        finder_calls(tmp_path, ctx)[kind]()
    t.join()
    assert time.time() - t0 < 30
    assert sleepers and all(p.poll() is not None for p in sleepers)


def test_stop_ends_the_hair_finder(tmp_path, sleepers):
    from PIL import Image

    pic = tmp_path / "front.png"
    Image.new("RGBA", (8, 8), (10, 10, 10, 255)).save(pic)
    ctx = make_ctx()
    t = stop_soon(ctx, sleepers)
    with pytest.raises(JobCancelled):
        hair_outline.find(None, {"front": pic}, tmp_path / "h", ctx)
    t.join()
    assert all(p.poll() is not None for p in sleepers)


@pytest.mark.parametrize("kind", ["glow", "sign"])
def test_stop_before_the_process_exists_starts_nothing(tmp_path, sleepers, kind):
    ctx = make_ctx()
    ctx.cancelled = True
    with pytest.raises(JobCancelled):
        finder_calls(tmp_path, ctx)[kind]()
    assert not sleepers


def test_registering_after_a_stop_kills_at_once():
    ctx = make_ctx()
    ctx.cancelled = True
    p = subprocess.Popen(SLEEPER)
    try:
        ctx.register_process(p)
        assert p.wait(timeout=20) != 0
    finally:
        if p.poll() is None:
            p.kill()


def test_rerouting_before_registering_also_kills():
    ctx = make_ctx()
    ctx.rerouted = True
    p = subprocess.Popen(SLEEPER)
    try:
        ctx.register_process(p)
        assert p.wait(timeout=20) != 0
    finally:
        if p.poll() is None:
            p.kill()


def test_no_glow_file_is_written_after_a_stop(tmp_path, sleepers):
    ctx = make_ctx()
    t = stop_soon(ctx, sleepers)
    with pytest.raises(JobCancelled):
        glow.finder_gains(None, {"images": [np.zeros((8, 8, 3), dtype=np.float32)]}, tmp_path / "glow", ctx=ctx)
    t.join()
    assert not list((tmp_path / "glow").glob("*_gain.npy"))
    assert not (tmp_path / "glow" / "glow_report.json").exists()


def test_stop_ends_the_collider_build_and_writes_nothing(tmp_path, sleepers):
    ctx = make_ctx()
    t = stop_soon(ctx, sleepers)
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    f = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    with pytest.raises(JobCancelled):
        colliders.decompose(v, f, 4, ctx=ctx, work=tmp_path)
    t.join()
    assert all(p.poll() is not None for p in sleepers)
    assert not list(tmp_path.iterdir())   # the scratch folder is gone too


def test_collider_build_checks_for_a_stop_before_writing(tmp_path, monkeypatch):
    ctx = make_ctx()
    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=float)
    f = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
    monkeypatch.setattr(colliders, "load_glb_zup", lambda g: (v, f))

    def stopped(*a, **k):
        ctx.cancelled = True
        return [(v, f)]
    monkeypatch.setattr(colliders, "decompose", stopped)
    with pytest.raises(JobCancelled):
        colliders.build("x.glb", tmp_path, "n", "prop_rigid", "decompose", None, ctx=ctx)
    assert not (tmp_path / "collider_parts.obj").exists()


def test_run_captured_without_a_context_is_subprocess_run(monkeypatch):
    seen = {}
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: seen.update(k) or subprocess.CompletedProcess(cmd, 0, "FINDER_OK", ""))
    r = tools.run_captured(["x"], env={"A": "1"}, timeout=5)
    assert r.stdout == "FINDER_OK" and seen["timeout"] == 5 and seen["capture_output"] and seen["text"]


def test_the_child_process_gives_the_same_parts_as_running_in_process(tmp_path):
    pytest.importorskip("coacd")
    tris = [(0, 1, 2), (0, 2, 3), (4, 6, 5), (4, 7, 6), (0, 4, 5), (0, 5, 1), (1, 5, 6), (1, 6, 2), (2, 6, 7), (2, 7, 3), (3, 7, 4), (3, 4, 0)]
    base = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    offsets = ([0, 0, 0], [1, 0, 0], [0, 1, 0])   # an L shape, so there is more than one part to find
    v = np.vstack([base + np.array(o, dtype=float) for o in offsets])
    f = np.vstack([np.array(tris) + 8 * n for n in range(len(offsets))])
    here = colliders.decompose_here(v, f, 4)
    child = colliders.decompose(v, f, 4, ctx=make_ctx(), work=tmp_path)
    assert len(here) == len(child)
    for (hv, hf), (cv, cf) in zip(here, child):
        assert np.allclose(hv, cv) and np.array_equal(hf, cf)


def _alive(pid: int) -> bool:
    out = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True).stdout
    return str(pid) in out


@pytest.mark.skipif(sys.platform != "win32", reason="process trees are ended with taskkill on Windows")
def test_a_stop_ends_the_processes_the_finder_started_too():
    code = ("import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); "
            "print(c.pid, flush=True); time.sleep(120)")
    ctx = make_ctx()
    parent = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    try:
        grandchild = int(parent.stdout.readline())
        assert _alive(grandchild)
        ctx.cancelled = True
        ctx.register_process(parent)
        parent.wait(timeout=20)
        deadline = time.time() + 10
        while _alive(grandchild) and time.time() < deadline:
            time.sleep(0.1)
        assert not _alive(grandchild)
    finally:
        parent.kill()
        parent.stdout.close()


def test_a_stopped_hair_finder_stops_the_step_instead_of_the_fallback(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from vgac import hair
    from vgac.stages import hair_detail

    monkeypatch.setattr(hair_detail, "skip_reason", lambda *a: None)
    monkeypatch.setattr(hair_detail, "pictures", lambda sc: {})
    called = []
    monkeypatch.setattr(hair, "find_hair", lambda *a, **k: called.append(1) or {})

    def stopped(*a, **k):
        raise JobCancelled()
    monkeypatch.setattr(hair_outline, "find", stopped)
    base = tmp_path / "b.png"
    base.write_bytes(b"")
    sc = SimpleNamespace(dir=tmp_path, settings=None, asset=SimpleNamespace(category="humanoid", id="a"), progress=lambda *a: None,
                         register=lambda k, p: None, ctx=make_ctx())
    with pytest.raises(JobCancelled):
        asyncio.run(hair_detail.find(sc, tmp_path / "m.glb", {"base_color": base}, {}, {}))
    assert not called
