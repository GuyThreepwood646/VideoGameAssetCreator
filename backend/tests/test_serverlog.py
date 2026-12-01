"""Access lines with timings, the event-loop lag logger and the quieter client log (vgac/serverlog.py)."""

from __future__ import annotations

import asyncio
import logging
import re
import time

import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from vgac import serverlog


def test_access_line_has_status_and_milliseconds(caplog):
    app = FastAPI()
    app.add_middleware(serverlog.AccessLog)

    @app.get("/x")
    def x() -> dict:
        return {}

    with caplog.at_level(logging.INFO, logger="vgac.access"):
        assert TestClient(app).get("/x").status_code == 200
    lines = [r.getMessage() for r in caplog.records if r.name == "vgac.access"]
    assert len(lines) == 1
    assert re.fullmatch(r"GET /x 200 \d+\.\d ms", lines[0]), lines[0]


def test_loop_hold_over_limit_logs_one_line_with_its_length(caplog):
    caplog.set_level(logging.WARNING, logger="vgac.loop")

    async def scenario() -> None:
        task = asyncio.create_task(serverlog.watch_loop(interval=0.05, limit=0.5))
        await asyncio.sleep(0.12)
        time.sleep(1.0)  # the planted hold: a synchronous block of the loop
        await asyncio.sleep(0.12)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    lines = [r.getMessage() for r in caplog.records if r.name == "vgac.loop"]
    assert len(lines) == 1, lines
    held = float(re.search(r"held for ([\d.]+) s", lines[0]).group(1))
    assert 0.9 <= held <= 1.3, lines[0]


def test_loop_without_a_hold_logs_nothing(caplog):
    caplog.set_level(logging.WARNING, logger="vgac.loop")

    async def scenario() -> None:
        task = asyncio.create_task(serverlog.watch_loop(interval=0.05, limit=0.5))
        await asyncio.sleep(0.4)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert [r for r in caplog.records if r.name == "vgac.loop"] == []


def test_logging_failure_never_reaches_the_app(monkeypatch):
    def broken(*_a, **_k):
        raise RuntimeError("log sink is gone")

    monkeypatch.setattr(serverlog.loop_log, "warning", broken)

    async def scenario() -> bool:
        task = asyncio.create_task(serverlog.watch_loop(interval=0.05, limit=0.5))
        await asyncio.sleep(0.1)
        time.sleep(0.8)
        await asyncio.sleep(0.1)
        alive = not task.done()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return alive

    assert asyncio.run(scenario()) is True


def test_client_library_logs_only_warnings_and_up():
    logging.getLogger("httpx").setLevel(logging.INFO)  # the state before the call
    serverlog.quiet_client_logs()
    assert logging.getLogger("httpx").isEnabledFor(logging.WARNING)
    assert not logging.getLogger("httpx").isEnabledFor(logging.INFO)


def test_access_line_escapes_control_characters(caplog):
    app = FastAPI()
    app.add_middleware(serverlog.AccessLog)

    @app.get("/x/{v}")
    def x(v: str) -> dict:
        return {}

    with caplog.at_level(logging.INFO, logger="vgac.access"):
        TestClient(app).get("/x/a%0Afake")  # the decoded path holds a newline
    lines = [r.getMessage() for r in caplog.records if r.name == "vgac.access"]
    assert len(lines) == 1, lines
    assert "\n" not in lines[0] and "%0A" in lines[0], lines[0]


def test_failed_loop_watcher_still_lets_the_queue_stop(settings, monkeypatch):
    from vgac import jobs
    from vgac.main import app

    stopped: list[bool] = []
    real_stop = jobs.JobQueue.stop

    async def recording_stop(self):
        stopped.append(True)
        await real_stop(self)

    async def broken_watch(*_a, **_k):
        raise RuntimeError("the watcher failed")

    monkeypatch.setattr(jobs.JobQueue, "stop", recording_stop)
    monkeypatch.setattr(serverlog, "watch_loop", broken_watch)
    with TestClient(app):
        pass  # the app starts and shuts down; the failed watcher must not stop the queue from stopping
    assert stopped == [True]


def test_planted_hold_through_the_app_logs_one_line_and_none_after_shutdown(settings, caplog):
    from starlette.routing import Route

    from vgac.main import app

    async def hold(request):
        time.sleep(0.8)  # blocks the app's event loop; an async endpoint runs on it
        return JSONResponse({})

    route = Route("/api/_pl285_hold", hold, methods=["GET"])
    app.router.routes.insert(0, route)  # before the static mount at "/", which would catch it
    caplog.set_level(logging.WARNING, logger="vgac.loop")
    try:
        with TestClient(app) as c:
            time.sleep(0.3)  # let the watcher run a few quiet wake-ups first
            assert c.get("/api/_pl285_hold").status_code == 200
            time.sleep(0.3)
        after_shutdown = len([r for r in caplog.records if r.name == "vgac.loop"])
        time.sleep(0.8)
        lines = [r.getMessage() for r in caplog.records if r.name == "vgac.loop"]
    finally:
        app.router.routes.remove(route)
    assert after_shutdown == 1 and len(lines) == 1, lines
