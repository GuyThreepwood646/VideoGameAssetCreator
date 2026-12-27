"""The app on the owner's phone over Meshnet (vgac/phone.py): who the gate lets in, and the settings route."""

from __future__ import annotations

import asyncio
import json

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from vgac import phone

PC, PHONE, OTHER = "100.82.149.83", "100.121.29.116", "100.99.0.7"


@pytest.fixture
def saved(tmp_path, monkeypatch):
    path = tmp_path / "phone.json"
    monkeypatch.setattr(phone, "config_path", path)

    def write(**d):
        path.write_text(json.dumps(d), encoding="utf-8")
    return write


def _call(scope_type: str, server: str, client: str, host: str) -> tuple[int | None, bool]:
    """Run one call through the gate; answer (status or websocket close code, whether the app was reached)."""
    reached = []

    async def app(scope, receive, send):
        reached.append(True)

    sent = []

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b""}

    scope = {"type": scope_type, "server": (server, 8765), "client": (client, 5000), "path": "/",
             "headers": [(b"host", f"{host}:8765".encode())], "method": "GET", "query_string": b""}
    asyncio.run(phone.Gate(app)(scope, receive, send))
    code = next((m.get("status") or m.get("code") for m in sent if m["type"] in ("http.response.start", "websocket.close")), None)
    return code, bool(reached)


def test_loopback_keeps_the_host_rule(saved):
    assert _call("http", "127.0.0.1", "127.0.0.1", "127.0.0.1") == (None, True)
    assert _call("http", "127.0.0.1", "127.0.0.1", "localhost") == (None, True)
    assert _call("http", "127.0.0.1", "127.0.0.1", "evil.example") == (400, False)  # DNS rebinding


def test_meshnet_address_answers_only_the_saved_phone_while_on(saved):
    saved(on=True, address=PC, phone_ip=PHONE)
    assert _call("http", PC, PHONE, PC) == (None, True)
    assert _call("websocket", PC, PHONE, PC) == (None, True)
    assert _call("http", PC, OTHER, PC) == (403, False)
    assert _call("websocket", PC, OTHER, PC) == (1008, False)
    assert _call("http", PC, PHONE, "evil.example") == (403, False)
    saved(on=False, address=PC, phone_ip=PHONE)
    assert _call("http", PC, PHONE, PC) == (403, False)


def test_nothing_saved_refuses_the_meshnet_address(saved):
    assert _call("http", PC, PHONE, PC) == (403, False)


def test_phone_origin_is_allowed_only_while_on(saved):
    from vgac.main import is_allowed_origin
    assert not is_allowed_origin(f"http://{PC}:8765")
    saved(on=True, address=PC, phone_ip=PHONE)
    assert is_allowed_origin(f"http://{PC}:8765")
    assert not is_allowed_origin(f"http://{OTHER}:8765")


def test_settings_route_checks_saves_and_refuses_the_phone(saved, monkeypatch):
    applied = []

    async def apply():
        applied.append(True)
    monkeypatch.setattr(phone.listener, "apply", apply)
    monkeypatch.setattr(phone, "found_addresses", lambda: [{"address": PC, "adapter": "NordLynx"}])
    app = FastAPI()
    app.include_router(phone.router)
    c = TestClient(app)
    assert c.get("/api/phone").json()["on"] is False
    assert c.put("/api/phone", json={"on": True, "address": "192.168.1.5", "phone_ip": PHONE}).status_code == 400
    assert c.put("/api/phone", json={"on": True, "address": PC, "phone_ip": PC}).status_code == 400
    assert c.put("/api/phone", json={"on": True, "address": PC}).status_code == 400
    r = c.put("/api/phone", json={"on": True, "address": f" {PC} ", "phone_ip": PHONE})
    assert r.status_code == 200 and applied
    d = r.json()
    assert d["on"] and d["url"] == f"http://{PC}:8765"
    assert f"-LocalAddress {PC} -LocalPort 8765 -RemoteAddress {PHONE}" in d["firewall_command"]
    assert phone.load() == {"on": True, "address": PC, "phone_ip": PHONE}

    # The same route reached on the Meshnet address (from the phone) may read but not change.
    app2 = FastAPI()
    app2.include_router(phone.router)

    @app2.middleware("http")
    async def as_phone(request: Request, call_next):
        request.scope["server"] = (PC, 8765)
        return await call_next(request)
    c2 = TestClient(app2)
    assert c2.get("/api/phone").json()["from_phone"] is True
    assert c2.put("/api/phone", json={"on": False}).status_code == 403
    assert phone.load()["on"] is True


def test_listener_waits_when_the_address_is_missing(saved, monkeypatch):
    saved(on=True, address=OTHER, phone_ip=PHONE)  # an address this machine does not have
    monkeypatch.setattr(phone, "found_addresses", lambda: [])
    lst = phone.Listener()

    async def run():
        await lst.start(FastAPI())
        state = (lst.listening, lst.error, lst.retry is not None)
        await lst.stop()
        return state
    listening, error, retrying = asyncio.run(run())
    assert not listening and "Is Meshnet on?" in error and retrying


def test_listener_serves_and_stops_on_a_real_socket(saved, monkeypatch):
    # 127.0.0.2 stands in for the Meshnet address so the test needs no Meshnet; the gate is checked above.
    monkeypatch.setattr(phone, "load", lambda: {"on": True, "address": "127.0.0.2", "phone_ip": PHONE})
    monkeypatch.setattr(phone, "PORT", 18765)
    app = FastAPI()

    @app.get("/ping")
    def ping():
        return {"ok": True}
    lst = phone.Listener()

    async def run():
        await lst.start(app)
        for _ in range(50):
            if lst.server is not None and lst.server.started:
                break
            await asyncio.sleep(0.05)
        r, w = await asyncio.open_connection("127.0.0.2", 18765)
        w.write(b"GET /ping HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        body = await asyncio.wait_for(r.read(), 5)
        w.close()
        await lst.stop()
        return body, lst.listening
    body, still = asyncio.run(run())
    assert b'{"ok":true}' in body and not still


def test_listener_reopens_after_its_socket_is_closed(saved, monkeypatch):
    # A NordVPN reconnect drops the address and Windows closes the bound socket; the watch must open it again.
    monkeypatch.setattr(phone, "load", lambda: {"on": True, "address": "127.0.0.2", "phone_ip": PHONE})
    monkeypatch.setattr(phone, "PORT", 18766)
    monkeypatch.setattr(phone, "RETRY_SECONDS", 0.2)
    lst = phone.Listener()

    async def connects() -> bool:
        try:
            _, w = await asyncio.wait_for(asyncio.open_connection("127.0.0.2", 18766), 2)
        except OSError:
            return False
        w.close()
        return True

    async def run():
        await lst.start(FastAPI())
        await asyncio.sleep(0.3)
        first = lst.server
        for s in first.servers:  # what the reconnect does to the socket
            s.close()
        await asyncio.sleep(0.1)
        dead = await connects()
        for _ in range(40):
            await asyncio.sleep(0.1)
            if lst.server is not first and await connects():
                break
        back = await connects()
        await lst.stop()
        return dead, back, lst.server is not first
    dead, back, replaced = asyncio.run(run())
    assert not dead and back and replaced
