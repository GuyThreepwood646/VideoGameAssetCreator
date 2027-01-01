"""On-demand start and idle stop of the ComfyUI instances (instances.py and its use in jobs.py). Every process call is
a stub (StubOps) and every ComfyUI answer is a fake, so nothing real is started, stopped or reached."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from vgac import comfy, instances, jobs, prefs, stages
from vgac.config import InstanceConfig
from vgac.instances import NotOwned, StartAborted, StartFailed, Supervisor

GPU = "test"
STARTING = f"Starting the graphics engine on {GPU} (about a minute)"


class StubOps:
    """Stands in for instances.ProcessOps: records spawns and kills, never touches a real process."""

    def __init__(self) -> None:
        self.spawned: list[dict[str, Any]] = []
        self.killed: list[int] = []
        self.alive_pids: set[int] = set()
        self.matches: dict[str, list[int]] = {}
        self.open_ports: set[str] = set()
        self.next_pid = 5000
        self.on_spawn = None

    def spawn(self, script: Path, cwd: Path, out_log: Path, err_log: Path) -> int:
        self.next_pid += 1
        pid = self.next_pid
        self.alive_pids.add(pid)
        self.spawned.append({"pid": pid, "script": Path(script), "out": Path(out_log), "err": Path(err_log)})
        if self.on_spawn is not None:
            self.on_spawn(pid, Path(script))
        return pid

    def alive(self, pid: int) -> bool:
        return pid in self.alive_pids

    def create_time(self, pid: int) -> float | None:
        return 100.0 if pid in self.alive_pids else None

    def kill_tree(self, pid: int) -> None:
        self.killed.append(pid)
        self.alive_pids.discard(pid)

    def find(self, match: str) -> list[int]:
        return list(self.matches.get(match, []))

    def port_open(self, url: str) -> bool:
        return url in self.open_ports


class FakeClient:
    def __init__(self, up_after: int | None = None) -> None:
        self.up = False
        self.calls = 0
        self.up_after = up_after  # comes up on this many-th /system_stats

    async def cached_vram_summary(self, max_age: float = 5.0) -> dict[str, Any]:
        self.calls += 1
        if self.up_after is not None and self.calls >= self.up_after:
            self.up = True
        return {"reachable": self.up, "devices": []}

    def forget_cache(self) -> None:
        pass


def _scripted(settings, tmp_path: Path, timeout: float = 5.0):
    script = tmp_path / "start-comfy-x.ps1"
    script.write_text("# stub\n", encoding="utf-8")
    inst = {n: i.model_copy(update={"start_script": script, "start_timeout_seconds": timeout, "process_match": f"--port-of-{n}"})
            for n, i in settings.instances.items()}
    return settings.model_copy(update={"instances": inst})


def _unscripted(settings):
    return settings.model_copy(update={"instances": {n: i.model_copy(update={"start_script": None})
                                                     for n, i in settings.instances.items()}})


# --- the supervisor on its own ---------------------------------------------------------------------------------------


def test_ensure_running_starts_stub_and_waits(settings, tmp_path):
    s = _scripted(settings, tmp_path)
    ops = StubOps()
    client = FakeClient(up_after=4)
    changes: list[str] = []
    sup = Supervisor(s, {"a": client, "b": FakeClient()}, ops=ops, on_change=changes.append, poll_seconds=0.01,
                     project_dir=tmp_path)
    assert sup.can_start("a") and sup.state("a") == "stopped" and not sup.owned("a")
    asyncio.run(sup.ensure_running("a"))
    assert len(ops.spawned) == 1
    sp = ops.spawned[0]
    assert sp["script"].name == "start-comfy-x.ps1"
    assert sp["out"] == tmp_path / "runtime" / "logs" / "comfy-a.out.log"
    assert sp["err"] == tmp_path / "runtime" / "logs" / "comfy-a.err.log"
    assert sup.state("a") == "running" and sup.owned("a") and client.up
    assert changes == ["a", "a"]  # starting, then running
    # Ownership survives a backend restart (engines.json), and a pid that is no longer ours is not adopted.
    stored = json.loads((s.library_path / instances.OWNED_FILE).read_text(encoding="utf-8"))
    assert stored["a"]["pid"] == sp["pid"]
    again = Supervisor(s, {"a": client, "b": FakeClient()}, ops=ops, project_dir=tmp_path)
    assert again.owned("a") and not again.owned("b")
    ops.alive_pids.clear()
    assert not Supervisor(s, {"a": client, "b": FakeClient()}, ops=ops, project_dir=tmp_path).owned("a")
    # Already answering: nothing is started.
    ops2 = StubOps()
    up = FakeClient()
    up.up = True
    sup2 = Supervisor(s, {"a": up, "b": FakeClient()}, ops=ops2, poll_seconds=0.01, project_dir=tmp_path)
    asyncio.run(sup2.ensure_running("a"))
    assert ops2.spawned == [] and sup2.state("a") == "running" and not sup2.owned("a")


def test_no_start_when_a_matching_process_or_open_port_exists(settings, tmp_path):
    s = _scripted(settings, tmp_path)
    ops = StubOps()
    ops.matches["--port-of-b"] = [4242]  # someone else (the launcher) is starting it
    client = FakeClient(up_after=3)
    sup = Supervisor(s, {"a": FakeClient(), "b": client}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    asyncio.run(sup.ensure_running("b"))
    assert ops.spawned == [] and sup.state("b") == "running" and not sup.owned("b")
    # The port listening counts the same.
    ops2 = StubOps()
    ops2.open_ports.add(s.instances["a"].url)
    sup2 = Supervisor(s, {"a": FakeClient(up_after=2), "b": FakeClient()}, ops=ops2, poll_seconds=0.01, project_dir=tmp_path)
    asyncio.run(sup2.ensure_running("a"))
    assert ops2.spawned == []


def test_failed_starts_give_plain_reasons(settings, tmp_path):
    s = _scripted(settings, tmp_path, timeout=0.2)
    ops = StubOps()
    sup = Supervisor(s, {"a": FakeClient(), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    with pytest.raises(StartFailed, match="did not answer within 0.2 seconds"):
        asyncio.run(sup.ensure_running("a"))
    assert sup.state("a") == "failed" and "comfy-a.err.log" in sup.last_error("a")
    assert sup.failed() == {"a"}
    # Timed out but still loading: it stays ours, and the next try waits for it instead of starting a second copy.
    assert sup.owned("a")
    sup.clear_failed("a")
    assert sup.state("a") == "stopped" and sup.last_error("a") == ""
    with pytest.raises(StartFailed):
        asyncio.run(sup.ensure_running("a"))
    assert len(ops.spawned) == 1
    # The process closes while starting.
    ops.on_spawn = lambda pid, script: ops.alive_pids.discard(pid)
    with pytest.raises(StartFailed, match="closed while starting"):
        asyncio.run(sup.ensure_running("b"))
    # No script on disk.
    missing = s.model_copy(update={"instances": {**s.instances, "a": s.instances["a"].model_copy(
        update={"start_script": tmp_path / "nope.ps1"})}})
    sup3 = Supervisor(missing, {"a": FakeClient(), "b": FakeClient()}, ops=StubOps(), poll_seconds=0.01, project_dir=tmp_path)
    with pytest.raises(StartFailed, match="was not found"):
        asyncio.run(sup3.ensure_running("a"))
    # No script configured at all: nothing can be started.
    bare = Supervisor(_unscripted(settings), {"a": FakeClient(), "b": FakeClient()}, ops=StubOps(), project_dir=tmp_path)
    assert not bare.can_start("a")


def test_stop_refuses_a_process_it_does_not_own(settings, tmp_path):
    s = _scripted(settings, tmp_path)
    ops = StubOps()
    ops.matches["--port-of-a"] = [777]
    ops.alive_pids.add(777)
    sup = Supervisor(s, {"a": FakeClient(up_after=1), "b": FakeClient(up_after=3)}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    asyncio.run(sup.ensure_running("a"))  # running, started by someone else
    with pytest.raises(NotOwned):
        sup.stop("a")
    assert not sup.stop_if_owned("a")
    assert ops.killed == []
    # One it started is stopped, whole tree.
    asyncio.run(sup.ensure_running("b"))
    pid = ops.spawned[0]["pid"]
    sup.stop("b")
    assert ops.killed == [pid] and sup.state("b") == "stopped" and not sup.owned("b")


# --- through the job queue and the API --------------------------------------------------------------------------


@pytest.fixture
def settings_path(tmp_path: Path) -> Path:
    script = tmp_path / "start-comfy-x.ps1"
    script.write_text("# stub\n", encoding="utf-8")
    cfg = {
        "instances": {
            "a": {"url": "http://127.0.0.1:9", "gpu": GPU, "role": "3d", "start_script": str(script),
                  "start_timeout_seconds": 30, "process_match": "--port-of-a"},
            "b": {"url": "http://127.0.0.1:10", "gpu": GPU, "role": "images", "output_dir": str(tmp_path / "comfy_out"),
                  "start_script": str(script), "start_timeout_seconds": 30, "process_match": "--port-of-b"},
        },
        "library_path": str(tmp_path / "library"),
        "blender_exe": None,
        "unity_exe": None,
        "comfy_input_dir": str(tmp_path / "comfy_in"),
        "min_free_ram_gb": 0,
        "job_timeout_seconds": 60,
    }
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch):
    """Stub processes, fake ComfyUI answers (`up` by instance), fake job execution."""
    ops = StubOps()
    up = {"a": False, "b": False}
    ran: list[dict[str, Any]] = []
    freed: list[str] = []

    async def vram_summary(self):
        return {"reachable": bool(up.get(self.name)), "devices": [{"vram_total": 8 * 1024**3, "vram_free": 6 * 1024**3}]}

    async def free(self):
        freed.append(self.name)
        return True

    async def execute(ctx, kind, payload):
        ran.append({"kind": kind, "instance": ctx.instance, "job_id": ctx.job_id})

    monkeypatch.setattr(instances, "ProcessOps", lambda: ops)
    monkeypatch.setattr(instances, "POLL_SECONDS", 0.05)
    monkeypatch.setattr(jobs, "IDLE_CHECK_SECONDS", 3600.0)
    monkeypatch.setattr(comfy.ComfyClient, "vram_summary", vram_summary)
    monkeypatch.setattr(comfy.ComfyClient, "free", free)
    monkeypatch.setattr(stages, "execute", execute)
    return {"ops": ops, "up": up, "ran": ran, "freed": freed}


@pytest.fixture
def client(settings, world):
    from vgac.main import app

    with TestClient(app) as c:
        yield c


def wait_for(fn, timeout: float = 15.0, what: str = "condition"):
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        last = fn()
        if last:
            return last
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}; last {last!r}")


def _asset(client: TestClient) -> dict[str, Any]:
    p = client.post("/api/projects", json={"name": "P"}).json()
    return client.post(f"/api/projects/{p['id']}/assets", json={"name": "Knight", "category": "humanoid", "style_preset": "painted", "prompt": "a knight"}).json()


def _gpu(client: TestClient, name: str) -> dict[str, Any]:
    return next(r for r in client.get("/api/gpus").json() if r["instance"] == name)


def _job(client: TestClient, job_id: str) -> dict[str, Any]:
    return client.get(f"/api/jobs/{job_id}").json()


def test_job_waits_while_engine_starts_then_runs(client, world):
    ops, up = world["ops"], world["up"]
    assert _gpu(client, "b")["state"] == "stopped" and _gpu(client, "b")["can_start"] is True
    a = _asset(client)
    out = client.post(f"/api/assets/{a['id']}/stages/concept/run", json={}).json()
    jid = out["job"]["id"]
    assert out["job"]["instance"] == "b"
    j = wait_for(lambda: (lambda j: j if j["message"] == STARTING else None)(_job(client, jid)), what="the starting message")
    assert j["status"] == "queued"
    assert client.get(f"/api/versions/{out['version']['id']}").json()["status"] == "queued"
    wait_for(lambda: ops.spawned, what="the engine to be started")
    g = _gpu(client, "b")
    assert g["state"] == "starting" and g["owned"] is True
    assert [s["pid"] for s in ops.spawned] == [ops.next_pid] and world["ran"] == []
    up["b"] = True
    wait_for(lambda: _job(client, jid)["status"] == "done", what="the job to finish")
    assert [r["instance"] for r in world["ran"]] == ["b"]
    g = _gpu(client, "b")
    assert g["state"] == "running" and g["owned"] is True and g["last_error"] == ""
    # The next job finds it running and starts nothing more.
    nxt = client.post(f"/api/assets/{a['id']}/stages/concept/run", json={}).json()
    wait_for(lambda: _job(client, nxt["job"]["id"])["status"] == "done", what="the second job")
    assert len(ops.spawned) == 1


def test_failed_start_reroutes_or_parks_with_reason(client, world):
    ops, up = world["ops"], world["up"]
    q = jobs.active_queue()
    q.settings.instances["b"].start_timeout_seconds = 0.3
    up["a"] = True  # a is running, started outside the app; b never comes up
    a = _asset(client)
    out = client.post(f"/api/assets/{a['id']}/stages/concept/run", json={}).json()
    jid = out["job"]["id"]
    assert out["job"]["instance"] == "b"
    j = wait_for(lambda: (lambda j: j if j["status"] == "done" else None)(_job(client, jid)), what="the job to finish on a")
    assert j["instance"] == "a" and j["status"] == "done"
    assert [r["instance"] for r in world["ran"]] == ["a"]
    g = _gpu(client, "b")
    assert g["state"] == "failed" and "did not answer within 0.3 seconds" in g["last_error"]
    # Card a may not rig in this test, so a new rig job has nowhere else to go: it waits on b with the reason.
    q.allowed_kinds = {"a": ["pictures", "model", "review"]}
    target, message = q.place("rig", "humanoid")
    assert target == "b"
    assert message.startswith(f"Could not start the graphics engine on {GPU}: it did not answer within")
    assert message.endswith("It will try again when you press Try again or turn the card off and on.")
    rig = q.submit("b", "rig.run", a["id"], None, {"version_id": None}, message=message)
    time.sleep(0.5)
    assert _job(client, rig.id)["status"] == "queued" and len(ops.spawned) == 1
    # a stays running and is not ours: its note says so.
    ga = _gpu(client, "a")
    assert ga["state"] == "running" and ga["owned"] is False
    assert ga["note"].endswith("Started outside the app; the app leaves it running.")
    # Try again: b starts (its first copy is still ours and loading, so no second copy), comes up, the rig runs.
    q.settings.instances["b"].start_timeout_seconds = 30
    rows = client.post("/api/gpus/b/start").json()
    assert next(r for r in rows if r["instance"] == "b")["state"] in ("starting", "stopped")
    up["b"] = True
    wait_for(lambda: _job(client, rig.id)["status"] == "done", what="the rig job")
    assert len(ops.spawned) == 1 and _gpu(client, "b")["state"] == "running"


def test_card_that_is_off_is_never_started(client, world):
    ops = world["ops"]
    client.put("/api/gpus/b", json={"enabled": False})
    assert _gpu(client, "b")["state"] == "off"
    q = jobs.active_queue()
    a = _asset(client)
    rig = q.submit("b", "rig.run", a["id"], None, {"version_id": None}, message=jobs.waiting_message("b", q.settings))
    r = client.post("/api/gpus/b/start")
    assert r.status_code == 409 and "turned off" in r.json()["detail"]
    time.sleep(0.6)
    assert ops.spawned == [] and _job(client, rig.id)["status"] == "queued"
    # A host job never starts anything either.
    q.submit("host", "prep.run", a["id"], None, {"version_id": None})
    wait_for(lambda: any(x["instance"] == "host" for x in world["ran"]), what="the host job")
    assert ops.spawned == []


def test_idle_stop_only_for_owned_and_after_the_delay(client, world, settings):
    ops, up = world["ops"], world["up"]
    q = jobs.active_queue()
    sup = q.supervisor
    now = [1000.0]
    sup.clock = lambda: now[0]
    # a: started by the app. b: already running, started by someone else.
    up["b"] = True
    client.post("/api/gpus/a/start")
    wait_for(lambda: sup.state("a") == "starting", what="a starting")
    up["a"] = True
    wait_for(lambda: _gpu(client, "a")["state"] == "running", what="a running")
    assert _gpu(client, "a")["owned"] is True and _gpu(client, "b")["owned"] is False
    for name in ("a", "b"):
        rows = client.put(f"/api/gpus/{name}", json={"stop_when_idle_minutes": 5}).json()
    assert all(r["stop_when_idle_minutes"] == 5 for r in rows)
    assert json.loads((settings.library_path / prefs.PREFS_FILE).read_text(encoding="utf-8"))["stop_when_idle_minutes"] == {"a": 5, "b": 5}
    assert client.put("/api/gpus/a", json={"stop_when_idle_minutes": -1}).status_code == 422
    now[0] += 4 * 60
    assert q.idle_check() == [] and ops.killed == []
    now[0] += 2 * 60
    assert q.idle_check() == ["a"]
    assert ops.killed == [ops.spawned[0]["pid"]]
    up["a"] = False
    assert _gpu(client, "a")["state"] == "stopped" and _gpu(client, "a")["owned"] is False
    # b is never stopped: not by the idle check, not by the Stop button.
    now[0] += 60 * 60
    assert q.idle_check() == []
    r = client.post("/api/gpus/b/stop")
    assert r.status_code == 409 and "not started by the app" in r.json()["detail"]
    assert ops.killed == [ops.spawned[0]["pid"]]
    # 0 = never.
    client.put("/api/gpus/a", json={"stop_when_idle_minutes": 0})
    client.post("/api/gpus/a/start")
    wait_for(lambda: len(ops.spawned) == 2, what="a second start")
    up["a"] = True
    wait_for(lambda: _gpu(client, "a")["state"] == "running", what="a running again")
    now[0] += 24 * 60 * 60
    assert q.idle_check() == []


def test_turning_a_card_off_stops_an_owned_engine_after_freeing(client, world):
    ops, up = world["ops"], world["up"]
    client.post("/api/gpus/a/start")
    wait_for(lambda: len(ops.spawned) == 1, what="the start")
    up["a"] = True
    wait_for(lambda: _gpu(client, "a")["state"] == "running", what="a running")
    client.put("/api/gpus/a", json={"enabled": False})
    wait_for(lambda: ops.killed == [ops.spawned[0]["pid"]], what="the stop")
    assert "a" in world["freed"]
    assert _gpu(client, "a")["state"] == "off"
    # A card running outside the app is freed but left running when turned off.
    up["b"] = True
    client.put("/api/gpus/b", json={"enabled": False})
    wait_for(lambda: "b" in world["freed"], what="b freed")
    time.sleep(0.2)
    assert ops.killed == [ops.spawned[0]["pid"]]


def test_gpus_rows_and_events_carry_engine_state(client, world):
    rows = client.get("/api/gpus").json()
    for r in rows:
        assert {"state", "owned", "can_start", "stop_when_idle_minutes", "last_error"} <= set(r)
        assert r["state"] == "stopped" and r["owned"] is False and r["can_start"] is True and r["stop_when_idle_minutes"] == 0
    with client.websocket_connect("/api/ws/events") as ws:
        assert ws.receive_json()["type"] == "hello"
        client.post("/api/gpus/b/start")
        for _ in range(30):
            ev = ws.receive_json()
            if ev["type"] == "gpus" and next(g for g in ev["gpus"] if g["instance"] == "b")["state"] == "starting":
                break
        else:
            raise AssertionError("no gpus event with b starting")
    r = client.post("/api/gpus/z/start")
    assert r.status_code == 404


def test_no_start_script_means_no_start(settings, monkeypatch: pytest.MonkeyPatch):
    """Without a start_script (the default, and the other test modules' config) nothing is ever spawned."""
    ops = StubOps()
    monkeypatch.setattr(instances, "ProcessOps", lambda: ops)
    bare = settings.model_copy(update={"instances": {"a": InstanceConfig(url="http://127.0.0.1:9")}})
    sup = Supervisor(bare, {"a": FakeClient()}, ops=ops)
    assert not sup.can_start("a")
    unscripted = _unscripted(settings)
    q = jobs.JobQueue(unscripted)

    async def go():
        await q.start()
        try:
            assert all(not q.supervisor.can_start(n) for n in unscripted.instances)
            assert await q._prepare("b", "nope") is True
            assert all(x["can_start"] is False for x in q.gpus())
            with pytest.raises(ValueError, match="does not know where ComfyUI"):
                q.start_engine("b")
        finally:
            await q.stop()

    asyncio.run(go())
    assert ops.spawned == []


class LaunchOps(StubOps):
    """StubOps that also records launches of an engine command (instances.ProcessOps.launch)."""

    def __init__(self) -> None:
        super().__init__()
        self.launched: list[dict[str, Any]] = []

    def launch(self, argv: list[str], cwd: Path, env: dict[str, str], out_log: Path, err_log: Path) -> int:
        self.next_pid += 1
        self.alive_pids.add(self.next_pid)
        self.launched.append({"pid": self.next_pid, "argv": list(argv), "cwd": Path(cwd), "env": dict(env)})
        return self.next_pid


def test_engine_settings_start_the_command_not_a_script(settings, tmp_path):
    """An instance with `engine` is started from the command built from the settings (instances.engine_command),
    with CUDA_DEVICE_ORDER and SKINTOKEN_BLENDER_BIN; a script, if one is also set, is not used."""
    from vgac.config import EngineConfig

    comfy_dir = tmp_path / "comfy"
    py = comfy_dir / "ComfyUI" / ".venv" / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    blender = tmp_path / "blender.exe"
    s = _scripted(settings, tmp_path)
    eng = EngineConfig(comfy_dir=comfy_dir, python=py, cuda_device=1, user_dir=tmp_path / "u")
    s = s.model_copy(update={"blender_exe": blender, "instances": {
        **s.instances, "a": s.instances["a"].model_copy(update={"engine": eng})}})
    ops = LaunchOps()
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    assert sup.can_start("a")
    asyncio.run(sup.ensure_running("a"))
    assert ops.spawned == [] and len(ops.launched) == 1
    run = ops.launched[0]
    assert run["cwd"] == comfy_dir and run["argv"][0] == str(py) and run["argv"][1] == "-s"
    assert run["argv"][run["argv"].index("--cuda-device") + 1] == "1"
    assert run["argv"][run["argv"].index("--port") + 1] == "9"  # the port of the instance's url
    assert run["env"] == {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "SKINTOKEN_BLENDER_BIN": str(blender)}
    assert sup.owned("a") and sup.state("a") == "running"


@pytest.mark.parametrize("name", ["a", "b"])
def test_either_card_is_started_reported_and_stopped_the_same_way(settings, tmp_path, name):
    """Start, state and stop are the same for every card that has engine settings: the command is launched with the
    card's own temp folder, the engine is the app's (owned, running), and stop ends that process and nothing else."""
    from vgac.config import EngineConfig

    comfy_dir = tmp_path / "comfy"
    py = comfy_dir / "ComfyUI" / ".venv" / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True)
    py.write_text("", encoding="utf-8")
    s = _unscripted(settings)
    s = s.model_copy(update={"instances": {n: i.model_copy(update={"engine": EngineConfig(
        comfy_dir=comfy_dir, python=py, cuda_device=k, temp_dir=tmp_path / f"temp-{n}")})
        for k, (n, i) in enumerate(s.instances.items())}})
    ops = LaunchOps()
    sup = Supervisor(s, {n: FakeClient(up_after=3 if n == name else None) for n in s.instances}, ops=ops,
                     poll_seconds=0.01, project_dir=tmp_path)
    assert sup.can_start(name) and sup.state(name) == "stopped" and not sup.owned(name)
    asyncio.run(sup.ensure_running(name))
    assert len(ops.launched) == 1 and sup.state(name) == "running" and sup.owned(name)
    argv = ops.launched[0]["argv"]
    assert argv[argv.index("--temp-directory") + 1] == str(tmp_path / f"temp-{name}")
    assert argv[argv.index("--port") + 1] == str(instances.port_of(s.instances[name].url))
    sup.stop(name)
    assert ops.killed == [ops.launched[0]["pid"]] and sup.state(name) == "stopped" and not sup.owned(name)
    with pytest.raises(NotOwned):
        sup.stop(name)


def _engine_settings(settings, tmp_path, name="a", **folders):
    from vgac.config import EngineConfig

    comfy_dir = tmp_path / "comfy"
    py = comfy_dir / "ComfyUI" / ".venv" / "Scripts" / "python.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("", encoding="utf-8")
    s = _unscripted(settings)
    eng = EngineConfig(comfy_dir=comfy_dir, python=py, **folders)
    return s.model_copy(update={"instances": {
        **s.instances, name: s.instances[name].model_copy(update={"engine": eng, "start_timeout_seconds": 0.5})}})


def test_an_engine_finds_its_folders_when_it_starts(settings, tmp_path):
    """The engine's user, output and temp folders exist by the time its command runs."""
    folders = {"user_dir": tmp_path / "new" / "user", "output_dir": tmp_path / "new" / "out",
               "temp_dir": tmp_path / "new" / "temp"}
    s = _engine_settings(settings, tmp_path, **folders)
    there: list[bool] = []

    class Ops(LaunchOps):
        def launch(self, argv, cwd, env, out_log, err_log):
            there.extend(p.is_dir() for p in folders.values())
            return super().launch(argv, cwd, env, out_log, err_log)

    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=Ops(), poll_seconds=0.01,
                     project_dir=tmp_path)
    asyncio.run(sup.ensure_running("a"))
    assert there == [True, True, True]


def test_an_engine_that_closes_at_once_fails_with_what_it_said(settings, tmp_path):
    """A launched process that exits straight away is a failed start with its last words, also when something asked
    whether the engine is the app's in between (the card list does, and that forgets a process that has gone)."""
    s = _engine_settings(settings, tmp_path)
    ops = LaunchOps()
    sup: Supervisor

    class Asking(FakeClient):
        async def cached_vram_summary(self, max_age: float = 5.0) -> dict[str, Any]:
            if ops.launched:
                ops.alive_pids.clear()  # the process has exited
                err = sup.log_paths("a")[1]
                err.parent.mkdir(parents=True, exist_ok=True)
                err.write_text("usage: main.py\nmain.py: error: the path does not exist.\n\n", encoding="utf-8")
                assert sup.owned("a") is False
            return await super().cached_vram_summary(max_age)

    sup = Supervisor(s, {"a": Asking(), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    with pytest.raises(StartFailed, match="it closed while starting: main.py: error: the path does not exist."):
        asyncio.run(sup.ensure_running("a"))
    assert len(ops.launched) == 1 and sup.state("a") == "failed" and not sup.owned("a")
    assert "comfy-a.err.log" in sup.last_error("a")


def test_engine_with_a_missing_comfyui_fails_plainly(settings, tmp_path):
    from vgac.config import EngineConfig

    s = _unscripted(settings)
    eng = EngineConfig(comfy_dir=tmp_path / "gone", python=tmp_path / "gone" / "python.exe")
    s = s.model_copy(update={"instances": {**s.instances, "a": s.instances["a"].model_copy(update={"engine": eng})}})
    ops = LaunchOps()
    sup = Supervisor(s, {"a": FakeClient(), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    with pytest.raises(StartFailed, match="ComfyUI folder .* was not found"):
        asyncio.run(sup.ensure_running("a"))
    assert ops.launched == [] and sup.state("a") == "failed"


# --- whether someone else is starting the engine is looked up off the event loop -----------------------------------------


class HeldOps(StubOps):
    """StubOps whose `held` lookup stays in its thread until `let_go` is set, and which notes every lookup and start with
    its thread. A lookup on the event loop's own thread is not held, so it cannot stop the test."""

    def __init__(self, held: str = "") -> None:
        super().__init__()
        self.held = held
        self.inside, self.let_go, self.out = threading.Event(), threading.Event(), threading.Event()
        self.looked: list[tuple[str, str]] = []
        self.threads: list[tuple[str, int]] = []
        self.loop_thread = threading.get_ident()  # the tests run their loop in the thread that makes this

    def _look(self, kind: str, what: str) -> None:
        self.looked.append((kind, what))
        self.threads.append((kind, threading.get_ident()))
        if len(self.looked) > 50:
            raise AssertionError("looked for ever")
        if kind == self.held and not self.inside.is_set():
            self.inside.set()
            if threading.get_ident() != self.loop_thread:
                self.let_go.wait(30.0)
            self.out.set()

    def find(self, match: str) -> list[int]:
        self._look("find", match)
        return super().find(match)

    def port_open(self, url: str) -> bool:
        self._look("port", url)
        return super().port_open(url)

    def spawn(self, script: Path, cwd: Path, out_log: Path, err_log: Path) -> int:
        self.threads.append(("spawn", threading.get_ident()))
        return super().spawn(script, cwd, out_log, err_log)

    def off_the_loop(self) -> set[str]:
        return {kind for kind, thread in self.threads if thread != self.loop_thread}


def _limited(coro) -> Any:
    async def go():
        return await asyncio.wait_for(coro, 20)

    return asyncio.run(go())


def _start_and_meanwhile(sup: Supervisor, ops: HeldOps, meanwhile) -> BaseException | None:
    """Start engine a, call `meanwhile` while its lookup is held in a thread, and give how the start ended."""
    async def go():
        task = asyncio.ensure_future(sup.ensure_running("a"))
        end = time.monotonic() + 10
        while not ops.inside.is_set() and time.monotonic() < end:
            await asyncio.sleep(0.001)
        try:
            assert ops.inside.is_set() and not ops.out.is_set() and not task.done()
            got = meanwhile()
            if asyncio.iscoroutine(got):
                await got
            assert not ops.out.is_set()  # it was held all the while
        finally:
            ops.let_go.set()
        ended = (await asyncio.gather(task, return_exceptions=True))[0]
        await asyncio.sleep(0.01)  # whoever else waits for this start hears of it too
        return ended

    return _limited(go())


@pytest.mark.parametrize("held", ["find", "port"])
def test_the_app_answers_while_an_engine_start_looks_for_one(settings, tmp_path, held):
    s = _scripted(settings, tmp_path)
    ops = HeldOps(held)
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)

    async def others():
        for _ in range(20):
            await asyncio.sleep(0)
        assert sup.state("a") == "starting" and ops.spawned == []

    assert _start_and_meanwhile(sup, ops, others) is None
    assert ops.off_the_loop() == {"find", "port"}  # the start itself stays on the loop
    assert ops.looked == [("find", "--port-of-a"), ("port", s.instances["a"].url)]
    assert len(ops.spawned) == 1 and sup.state("a") == "running" and sup.owned("a")


def test_an_engine_command_is_launched_on_the_loop(settings, tmp_path):
    """A launch in a thread that a quitting app no longer waits for would leave an engine no one has written down."""
    threads: list[int] = []

    class Ops(LaunchOps):
        def launch(self, argv, cwd, env, out_log, err_log):
            threads.append(threading.get_ident())
            return super().launch(argv, cwd, env, out_log, err_log)

    sup = Supervisor(_engine_settings(settings, tmp_path), {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=Ops(), poll_seconds=0.01,
                     project_dir=tmp_path)
    _limited(sup.ensure_running("a"))
    assert threads == [threading.get_ident()] and sup.owned("a")


def test_the_time_for_a_start_counts_from_the_launch(settings, tmp_path):
    now = [1000.0]
    ops = HeldOps("find")
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path, clock=lambda: now[0])
    assert _start_and_meanwhile(sup, ops, lambda: now.__setitem__(0, 2000.0)) is None  # the look took longer than a start may
    assert len(ops.spawned) == 1 and sup.state("a") == "running"


def test_an_engine_process_that_is_found_spares_the_port_test(settings, tmp_path, caplog):
    ops = HeldOps()
    ops.matches["--port-of-a"] = [4242]
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    with caplog.at_level("INFO", logger="vgac.instances"):
        _limited(sup.ensure_running("a"))
    assert ops.looked == [("find", "--port-of-a")] and ops.spawned == [] and sup.state("a") == "running"
    assert "already being started outside the app (pid 4242)" in caplog.text


def test_without_process_match_only_the_port_is_tested(settings, tmp_path):
    s = _scripted(settings, tmp_path)
    s.instances["a"].process_match = None
    ops = HeldOps()
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    asyncio.run(sup.ensure_running("a"))
    assert ops.looked == [("port", s.instances["a"].url)] and len(ops.spawned) == 1


@pytest.mark.parametrize("held", ["find", "port"])
@pytest.mark.parametrize("found", [False, True])
def test_a_card_turned_off_while_its_start_looks_is_not_started(settings, tmp_path, held, found):
    ops = HeldOps(held)
    if found:
        ops.open_ports.add(settings.instances["a"].url)
    client = FakeClient()
    sup = Supervisor(_scripted(settings, tmp_path), {"a": client, "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)

    def off():
        sup.abort_start("a")
        client.up = True  # an engine that answers now is not waited for either

    assert isinstance(_start_and_meanwhile(sup, ops, off), StartAborted)
    assert ops.spawned == [] and sup.state("a") == "stopped" and not sup.owned("a")


@pytest.mark.parametrize("there", [False, True])
def test_a_conflict_seen_while_the_start_looks_counts_only_while_it_lasts(settings, tmp_path, there):
    """Another card's ComfyUI on the port stops the start with its reason. One that is gone again does not."""
    ops = HeldOps("find")
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(up_after=None if there else 4), "b": FakeClient()}, ops=ops,
                     poll_seconds=0.01, project_dir=tmp_path)
    real = sup.answers

    async def answers(name):
        got = await real(name)
        if ops.out.is_set():  # asked again after the look: what is true now
            sup.conflicts.pop("a", None)
            if there:
                sup.conflicts["a"] = "another card's"
        return got

    sup.answers = answers

    def seen():
        sup.conflicts["a"] = "another card's"
        if there:
            ops.open_ports.add(sup.current_url("a"))

    got = _start_and_meanwhile(sup, ops, seen)
    if there:
        assert isinstance(got, StartFailed) and not isinstance(got, StartAborted) and str(got) == "another card's"
        assert ops.spawned == [] and sup.state("a") == "failed" and sup.last_error("a") == "another card's"
    else:
        assert got is None and len(ops.spawned) == 1 and sup.state("a") == "running" and sup.last_error("a") == ""


@pytest.mark.parametrize("held", ["find", "port"])
def test_an_engine_found_at_another_address_while_the_start_looks_is_used(settings, tmp_path, held):
    """The address is tested again, so no second engine is started on the card of the one that was found."""
    ops = HeldOps(held)
    client = FakeClient()
    client.base_url = "http://127.0.0.1:18188"
    sup = Supervisor(_scripted(settings, tmp_path), {"a": client, "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)

    def found():
        client.base_url = "http://127.0.0.1:18190"
        ops.open_ports.add(client.base_url)
        client.up_after = client.calls + 2

    assert _start_and_meanwhile(sup, ops, found) is None
    assert [x for x in ops.looked if x[0] == "port"] == [("port", "http://127.0.0.1:18188"), ("port", "http://127.0.0.1:18190")]
    assert ops.spawned == [] and sup.state("a") == "running" and not sup.owned("a")


@pytest.mark.parametrize("found", [False, True])
def test_settings_changed_while_the_start_looks_are_looked_up_again(settings, tmp_path, found):
    """Whatever the look in progress finds: what it found was for the settings as they were."""
    s = _scripted(settings, tmp_path)
    ops = HeldOps("find")
    ops.matches["--port-of-a" if found else "--new"] = [4242]
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    assert _start_and_meanwhile(sup, ops, lambda: setattr(s.instances["a"], "process_match", "--new")) is None
    url = s.instances["a"].url
    if found:
        assert ops.looked == [("find", "--port-of-a"), ("find", "--new"), ("port", url)] and len(ops.spawned) == 1
    else:
        assert ops.looked == [("find", "--port-of-a"), ("port", url), ("find", "--new")] and ops.spawned == []
    assert sup.state("a") == "running"


def test_the_look_is_repeated_as_often_as_the_settings_change(settings, tmp_path):
    s = _scripted(settings, tmp_path)

    class Ops(HeldOps):
        def find(self, match):
            n = len([1 for k, _ in self.looked if k == "find"])
            if n < 4:
                s.instances["a"].process_match = f"--look-{n}"
            return super().find(match)

    ops = Ops()
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    _limited(sup.ensure_running("a"))
    assert [m for k, m in ops.looked if k == "find"] == ["--port-of-a", "--look-0", "--look-1", "--look-2", "--look-3"]
    assert len(ops.spawned) == 1 and sup.state("a") == "running"


def test_two_callers_share_one_look_and_one_start(settings, tmp_path):
    ops = HeldOps("find")
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01,
                     project_dir=tmp_path)
    second: list[asyncio.Task] = []

    async def another():
        second.append(asyncio.ensure_future(sup.ensure_running("a")))
        await asyncio.sleep(0.02)
        assert not second[0].done()

    assert _start_and_meanwhile(sup, ops, another) is None
    assert [k for k, _ in ops.looked] == ["find", "port"] and len(ops.spawned) == 1


@pytest.mark.parametrize("b_found", [False, True])
def test_two_engines_started_at_once_look_side_by_side_and_each_starts_its_own(settings, tmp_path, b_found):
    s = _scripted(settings, tmp_path)
    both = threading.Barrier(2, timeout=20.0)

    class Ops(HeldOps):
        def find(self, match):
            both.wait()  # passed only while both searches run
            return super().find(match)

    ops = Ops()
    if b_found:
        ops.matches["--port-of-b"] = [4242]
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient(up_after=3)}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)

    async def go():
        return await asyncio.gather(sup.ensure_running("a"), sup.ensure_running("b"), return_exceptions=True)

    assert _limited(go()) == [None, None]
    assert sorted(ops.looked) == sorted([("find", "--port-of-a"), ("find", "--port-of-b"), ("port", s.instances["a"].url)]
                                        + ([] if b_found else [("port", s.instances["b"].url)]))
    assert sup.state("a") == sup.state("b") == "running" and sup.owned("a") and sup.owned("b") is not b_found
    pids = [x["pid"] for x in ops.spawned]
    assert sorted(x["out"].name for x in ops.spawned) == ["comfy-a.out.log"] + ([] if b_found else ["comfy-b.out.log"])
    stored = json.loads((s.library_path / instances.OWNED_FILE).read_text(encoding="utf-8"))
    assert sorted(r["pid"] for r in stored.values()) == sorted(pids) and len(set(pids)) == len(pids)


def test_one_engines_look_does_not_hold_another_engines_start_up(settings, tmp_path):
    s = _scripted(settings, tmp_path)

    class Ops(HeldOps):
        def find(self, match):
            if match == "--port-of-a":
                return super().find(match)
            return []

    ops = Ops("find")
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient(up_after=3)}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)

    async def b():
        await sup.ensure_running("b")
        assert sup.state("b") == "running" and sup.state("a") == "starting"

    assert _start_and_meanwhile(sup, ops, b) is None
    assert len(ops.spawned) == 2 and sup.state("a") == "running"


def test_a_stop_of_one_engine_leaves_the_look_of_the_other_alone(settings, tmp_path):
    s = _scripted(settings, tmp_path)

    class Ops(HeldOps):
        def find(self, match):
            return super().find(match) if match == "--port-of-a" else []

    ops = Ops("find")
    sup = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient(up_after=3)}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)

    async def b():
        await sup.ensure_running("b")
        sup.stop("b")

    assert _start_and_meanwhile(sup, ops, b) is None
    assert [x["out"].name for x in ops.spawned] == ["comfy-b.out.log", "comfy-a.out.log"]
    assert ops.killed == [ops.spawned[0]["pid"]] and sup.state("a") == "running" and sup.owned("a") and not sup.owned("b")


@pytest.mark.parametrize("gone", [False, True])
def test_an_engine_taken_over_from_an_earlier_run_is_waited_for_without_a_look(settings, tmp_path, gone):
    """Its process is known, so nothing is searched for. One that has ended meanwhile is looked for like any other."""
    s = _scripted(settings, tmp_path)
    ops = HeldOps()
    ops.alive_pids.add(4242)
    s.library_path.mkdir(parents=True, exist_ok=True)
    (s.library_path / instances.OWNED_FILE).write_text(json.dumps({"a": {"pid": 4242, "created": 100.0}}), encoding="utf-8")
    sup = Supervisor(s, {"a": FakeClient(up_after=4), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    assert sup.owned("a")
    if gone:
        ops.alive_pids.clear()
    asyncio.run(sup.ensure_running("a"))
    assert sup.state("a") == "running" and sup.owned("a")
    if gone:
        assert [k for k, _ in ops.looked] == ["find", "port"] and len(ops.spawned) == 1
    else:
        assert ops.looked == [] and ops.spawned == []
    sup.stop("a")
    assert ops.killed == [ops.spawned[0]["pid"] if gone else 4242]


@pytest.mark.parametrize("held", ["find", "port"])
def test_the_app_can_quit_while_a_start_looks(settings, tmp_path, held):
    """Nothing is started afterwards, no process is recorded as the app's, and the next run starts the engine as usual."""
    s = _scripted(settings, tmp_path)
    ops = HeldOps(held)
    sup = Supervisor(s, {"a": FakeClient(), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)

    async def quit_now():
        t = time.monotonic()
        await sup.close()
        assert time.monotonic() - t < 10  # the lookup is not waited for

    assert isinstance(_start_and_meanwhile(sup, ops, quit_now), asyncio.CancelledError)
    assert ops.spawned == [] and sup.state("a") == "stopped" and not sup.owned("a") and not sup.starting("a")
    again = Supervisor(s, {"a": FakeClient(up_after=3), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    assert not again.owned("a")
    asyncio.run(again.ensure_running("a"))
    assert len(ops.spawned) == 1 and again.state("a") == "running" and again.owned("a")


def test_a_lookup_that_goes_wrong_starts_nothing(settings, tmp_path):
    class Broken(StubOps):
        def find(self, match):
            raise RuntimeError("broken")

    ops = Broken()
    sup = Supervisor(_scripted(settings, tmp_path), {"a": FakeClient(), "b": FakeClient()}, ops=ops, poll_seconds=0.01, project_dir=tmp_path)
    with pytest.raises(StartFailed, match="something unexpected went wrong .RuntimeError"):
        _limited(sup.ensure_running("a"))
    assert ops.spawned == [] and not sup.starting("a")
    assert sup.state("a") == "failed" and "RuntimeError" in sup.last_error("a")


@pytest.mark.parametrize("launcher, off, started", [("1", [], ["a", "b"]), ("1", ["a"], ["b"]), ("", [], [])])
def test_backend_start_brings_up_every_engine_that_is_on(settings, world, monkeypatch, launcher, off, started):
    """Under the launcher no job or request is needed for either engine; a card turned off and a bare backend are
    left alone."""
    from vgac.main import app

    monkeypatch.setenv("VGAC_LAUNCHER_RESTART", launcher)
    monkeypatch.delenv("VGAC_RESTART_ENGINES", raising=False)
    settings.library_path.mkdir(parents=True, exist_ok=True)
    (settings.library_path / "prefs.json").write_text(json.dumps({"disabled_instances": off}), encoding="utf-8")
    ops = world["ops"]
    ops.on_spawn = lambda pid, script: world["up"].update({n: True for n in started})
    with TestClient(app) as c:
        for name in started:
            wait_for(lambda: _gpu(c, name)["state"] == "running", what=f"engine {name} running")
        if not started:
            time.sleep(0.5)
        assert len(ops.spawned) == len(started)
