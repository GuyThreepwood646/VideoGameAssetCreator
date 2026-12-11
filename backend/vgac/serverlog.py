"""Logging for the running server: one timed line per HTTP request, a line when the event loop was held, and a
quieter client log for the engine calls.

The access line carries the status and the milliseconds the app took, so a slow request can be matched to its
time. The loop watcher is one task that wakes every quarter second and writes one line when a wake came more
than half a second late, which is how a synchronous block of the loop shows up in the log. Its own failures are
swallowed: logging must never reach the app.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any
from urllib.parse import quote

access_log = logging.getLogger("vgac.access")
loop_log = logging.getLogger("vgac.loop")

LOOP_INTERVAL = 0.25  # seconds between the watcher's wake-ups
LOOP_HOLD_LIMIT = 0.5  # a wake this many seconds late (or more) is written as a held loop

# GET paths the app window polls all the time (/api/suggest about six times a second). A successful, quick answer
# to one of these is routine and would fill backend.log within days, so its access line is dropped. Errors, slow
# answers, POSTs and every other path are still logged. Patterns are matched against the whole path.
QUIET_GET_PATHS = (
    r"/",
    r"/api/suggest",
    r"/api/health",
    r"/api/gpus",
    r"/api/setup",
    r"/api/assets/[^/]+",
    r"/api/assets/[^/]+/autopilot",
)
QUIET_GET_RE = re.compile("|".join(f"(?:{p})" for p in QUIET_GET_PATHS))
SLOW_REQUEST_MS = 1000.0  # a request that takes longer than this is logged even when it is a quiet poll


class AccessLog:
    """Pure ASGI middleware: writes `METHOD path status milliseconds` on vgac.access for each HTTP request.

    Errors that escape the app are logged as status 500 and raised again. WebSocket and lifespan scopes pass
    through unlogged."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status = {"code": 500}
        started = time.perf_counter()

        async def send_wrapper(message: dict) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            ms = (time.perf_counter() - started) * 1000
            if not _is_quiet(scope["method"], scope["path"], status["code"], ms):
                # the path is decoded by the server, so a %0A in the URL would arrive as a newline: quote it again
                path = quote(scope["path"], safe="/:@!$&'()*+,;=-._~")
                access_log.info("%s %s %d %.1f ms", scope["method"], path, status["code"], ms)


def _is_quiet(method: str, path: str, status: int, ms: float) -> bool:
    """True for a successful, quick GET of a routine polling path; those lines are not written."""
    return (method == "GET" and status < 400 and ms <= SLOW_REQUEST_MS
            and QUIET_GET_RE.fullmatch(path) is not None)


async def watch_loop(interval: float = LOOP_INTERVAL, limit: float = LOOP_HOLD_LIMIT) -> None:
    """Run until cancelled. Writes one vgac.loop line per wake that came more than `limit` seconds late."""
    last = time.monotonic()
    while True:
        await asyncio.sleep(interval)
        now = time.monotonic()
        held = now - last - interval
        last = now
        if held > limit:
            try:
                loop_log.warning("event loop held for %.2f s, at %s", held, time.strftime("%Y-%m-%d %H:%M:%S"))
            except Exception:  # noqa: BLE001 - a failing log sink must not reach the app
                pass


def quiet_client_logs() -> None:
    """The engine client logs one INFO line per successful call (queue, history, system_stats, many a second).
    Failures still surface as exceptions and warnings, so only the successful lines are dropped."""
    logging.getLogger("httpx").setLevel(logging.WARNING)
