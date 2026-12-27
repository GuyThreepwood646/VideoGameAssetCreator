"""The app on the owner's phone over NordVPN Meshnet (docs/PHONE.md). Off until it is turned on.

When on, the backend also listens on this PC's Meshnet address (port 8765, next to 127.0.0.1:8765) and answers only
the one phone address saved here. Every other caller on that address gets 403. Meshnet carries the traffic encrypted
between the two devices and proves which device sent it, so the phone needs no sign-in of its own; a Windows Firewall
rule (the command is in the answer, the person runs it as administrator) lets only the phone reach the port.

Saved in local/phone.json: {"on": bool, "address": "100.x.y.z", "phone_ip": "100.x.y.z"}.

Routes:
  GET /api/phone   the saved values, the Meshnet addresses this PC has now, whether it is listening (or why not), the
                   address to open on the phone and the firewall commands.
  PUT /api/phone   {on, address, phone_ip}: check and save, then start or stop the listener. Refused from the phone.

`gate` (pure ASGI, outermost but for the access log) replaces Starlette's TrustedHostMiddleware: loopback calls keep
the loopback host rule (DNS rebinding); a call that reached the Meshnet address must come from the phone and name
that address as its host.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import socket
from pathlib import Path
from typing import Any

import psutil
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel
from starlette.responses import PlainTextResponse

from . import config
from .atomicfile import write_text_atomic

log = logging.getLogger("vgac.phone")

router = APIRouter(prefix="/api/phone", tags=["setup"])

PORT = 8765
MESHNET = ipaddress.ip_network("100.64.0.0/10")  # the shared address range Meshnet gives devices
LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "[::1]", "::1", "testserver"})
LOOPBACK_CLIENTS = frozenset({"127.0.0.1", "::1", "testclient"})
RETRY_SECONDS = 15  # how often the listener is checked while on: started if it could not start, reopened if it died
RULE_NAME = "VGAC phone"

# Tests point this elsewhere.
config_path: Path = config.LOCAL_DIR / "phone.json"


def meshnet_ip(value: Any) -> str | None:
    """`value` as a Meshnet IPv4 address, or None."""
    try:
        ip = ipaddress.ip_address(str(value).strip())
    except ValueError:
        return None
    return str(ip) if ip.version == 4 and ip in MESHNET else None


def load() -> dict[str, Any]:
    try:
        d = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        d = {}
    if not isinstance(d, dict):
        d = {}
    address, phone_ip = meshnet_ip(d.get("address")), meshnet_ip(d.get("phone_ip"))
    good = bool(address and phone_ip and address != phone_ip)
    return {"on": good and d.get("on") is True, "address": address, "phone_ip": phone_ip}


def found_addresses() -> list[dict[str, str]]:
    """The Meshnet addresses this PC has now, with the adapter's name (NordLynx for NordVPN)."""
    out = []
    for name, addrs in psutil.net_if_addrs().items():
        for a in addrs:
            if a.family == socket.AF_INET and meshnet_ip(a.address):
                out.append({"address": a.address, "adapter": name})
    return out


# --- the gate ------------------------------------------------------------------------------------------------------


def _host_name(headers: list[tuple[bytes, bytes]]) -> str:
    for k, v in headers:
        if k == b"host":
            host = v.decode("latin-1").strip().lower()
            if host.startswith("["):
                return host[: host.find("]") + 1] if "]" in host else host
            return host.split(":", 1)[0]
    return ""


def allowed_origins() -> set[str]:
    """Origins added while the phone is served: the Meshnet address the phone opens."""
    cfg = load()
    return {f"http://{cfg['address']}:{PORT}"} if cfg["on"] else set()


class Gate:
    """Pure ASGI middleware for http and websocket calls; see the module docstring."""

    def __init__(self, app: Any):
        self.app = app

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        server = (scope.get("server") or ("", 0))[0]
        client = (scope.get("client") or ("", 0))[0]
        host = _host_name(scope.get("headers") or [])
        if meshnet_ip(server):
            cfg = load()
            ok = cfg["on"] and server == cfg["address"] and client == cfg["phone_ip"] and host == cfg["address"]
            if not ok:
                return await self._refuse(scope, receive, send, 403, "Not allowed from this device.")
        elif host not in LOOPBACK_HOSTS:
            return await self._refuse(scope, receive, send, 400, "Invalid host header")
        return await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(scope: dict, receive: Any, send: Any, status: int, text: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008})
            return
        await PlainTextResponse(text, status_code=status)(scope, receive, send)


def from_pc(request: Request) -> bool:
    """True for a call that reached the loopback listener (the PC itself), not the phone's."""
    server = (request.scope.get("server") or ("", 0))[0]
    return not meshnet_ip(server)


# --- the listener --------------------------------------------------------------------------------------------------


class _QuietServer:
    """Built on first use so importing this module does not import uvicorn's server for tests that never listen."""

    @staticmethod
    def make(app: Any, sock: socket.socket) -> Any:
        import uvicorn

        class Server(uvicorn.Server):
            @contextlib.contextmanager
            def capture_signals(self):  # the main server owns Ctrl+C and shutdown; this one is stopped by `stop`
                yield

        # A short graceful stop: an open event stream (the phone's /api/ws/events) would otherwise hold the stop forever.
        cfg = uvicorn.Config(app, lifespan="off", log_config=None, access_log=False, ws="auto", timeout_graceful_shutdown=2)
        return Server(cfg)


class Listener:
    def __init__(self) -> None:
        self.app: Any = None
        self.server: Any = None
        self.task: asyncio.Task | None = None
        self.retry: asyncio.Task | None = None
        self.address: str | None = None
        self.error: str | None = None
        self.lock: asyncio.Lock | None = None  # made in the running loop; one start or stop at a time

    def _lock(self) -> asyncio.Lock:
        if self.lock is None:
            self.lock = asyncio.Lock()
        return self.lock

    @property
    def listening(self) -> bool:
        return self.server is not None and self.task is not None and not self.task.done()

    async def apply(self) -> None:
        """Make the listener match the saved settings: start, move to a new address or stop."""
        async with self._lock():
            await self._apply()

    async def _apply(self) -> None:
        cfg = load()
        want = cfg["address"] if cfg["on"] else None
        if self.listening and self.address == want:
            return
        await self._stop_server()
        self.error = None
        if want is None or self.app is None:
            self._stop_retry()
            return
        self._start(want)
        self._ensure_retry()  # keeps watching while on: starts a listener that could not start, reopens one that died

    def _start(self, address: str) -> bool:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.bind((address, PORT))
        except OSError as e:
            sock.close()
            have = {a["address"] for a in found_addresses()}
            self.error = (f"Waiting for {address}: this PC does not have that address now. Is Meshnet on?"
                          if address not in have else f"Could not listen on {address}:{PORT}: {e.strerror or e}")
            log.info("phone listener not started: %s", self.error)
            return False
        sock.listen(64)
        sock.setblocking(False)
        self.error = None
        self.server = _QuietServer.make(self.app, sock)
        self.address = address
        self.task = asyncio.create_task(self._serve(self.server, sock))
        log.info("serving the app to the phone on http://%s:%d", address, PORT)
        return True

    async def _serve(self, server: Any, sock: socket.socket) -> None:
        try:
            await server.serve(sockets=[sock])
        except SystemExit:  # uvicorn exits on a failed start; that must not end the main server
            self.error = "The phone listener stopped."
            log.warning("phone listener exited")
        except Exception:
            self.error = "The phone listener stopped."
            log.warning("phone listener failed", exc_info=True)
        finally:
            with contextlib.suppress(OSError):
                sock.close()

    async def _stop_server(self) -> None:
        server, task = self.server, self.task
        self.server = self.task = None
        self.address = None
        if server is not None:
            server.should_exit = True
        if task is not None:
            try:
                await asyncio.wait_for(task, timeout=10)
            except asyncio.TimeoutError:
                task.cancel()

    def _ensure_retry(self) -> None:
        if self.retry is None or self.retry.done():
            self.retry = asyncio.create_task(self._retry_loop())

    def _stop_retry(self) -> None:
        if self.retry is not None and self.retry is not asyncio.current_task():
            self.retry.cancel()
        self.retry = None

    async def _alive(self) -> bool:
        """Whether the listening socket still takes connections. When NordVPN drops and restores the Meshnet address
        (a reconnect), Windows closes a socket bound to it while the server task keeps running."""
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection(self.address, PORT), timeout=3)
        except (OSError, asyncio.TimeoutError):
            return False
        w.close()
        with contextlib.suppress(OSError):
            await w.wait_closed()
        return True

    async def _retry_loop(self) -> None:
        while True:
            await asyncio.sleep(RETRY_SECONDS)
            async with self._lock():
                cfg = load()
                if not cfg["on"]:
                    return
                if self.listening and self.address == cfg["address"] and await self._alive():
                    continue
                if self.listening:
                    log.info("phone listener on %s stopped taking connections; opening it again", self.address)
                await self._stop_server()
                self._start(cfg["address"])

    async def start(self, app: Any) -> None:
        self.app = app
        await self.apply()

    async def stop(self) -> None:
        async with self._lock():
            self._stop_retry()
            await self._stop_server()


listener = Listener()


# --- routes --------------------------------------------------------------------------------------------------------


def describe(request: Request | None = None) -> dict[str, Any]:
    cfg = load()
    addr, phone = cfg["address"], cfg["phone_ip"]
    out: dict[str, Any] = {
        **cfg,
        "port": PORT,
        "found": found_addresses(),
        "listening": listener.listening,
        "error": listener.error if cfg["on"] else None,
        "url": f"http://{addr}:{PORT}" if addr else None,
        "firewall_command": (f'New-NetFirewallRule -DisplayName "{RULE_NAME}" -Direction Inbound -Action Allow '
                             f"-Protocol TCP -LocalAddress {addr} -LocalPort {PORT} -RemoteAddress {phone}")
        if addr and phone else None,
        "remove_command": f'Remove-NetFirewallRule -DisplayName "{RULE_NAME}"',
        "from_phone": request is not None and not from_pc(request),
    }
    return out


class PhoneIn(BaseModel):
    on: bool = False
    address: str | None = None
    phone_ip: str | None = None


@router.get("")
def get_phone(request: Request) -> dict[str, Any]:
    return describe(request)


@router.put("")
async def put_phone(body: PhoneIn, request: Request) -> dict[str, Any]:
    if not from_pc(request):
        raise HTTPException(403, "Change the phone settings on the PC.")
    values: dict[str, str | None] = {}
    for key, whose in (("address", "This PC's"), ("phone_ip", "The phone's")):
        text = (getattr(body, key) or "").strip()
        if not text:
            values[key] = None
            continue
        ip = meshnet_ip(text)
        if ip is None:
            raise HTTPException(400, f"{whose} Meshnet address looks like 100.x.y.z (between 100.64.0.0 and "
                                     f"100.127.255.255). \"{text}\" is not one.")
        values[key] = ip
    if values["address"] and values["address"] == values["phone_ip"]:
        raise HTTPException(400, "The PC's address and the phone's address must be different.")
    if body.on and not (values["address"] and values["phone_ip"]):
        raise HTTPException(400, "Give both Meshnet addresses before turning it on.")
    config_path.parent.mkdir(parents=True, exist_ok=True)
    write_text_atomic(config_path, json.dumps({"on": body.on, **values}, indent=2))
    await listener.apply()
    return describe(request)
