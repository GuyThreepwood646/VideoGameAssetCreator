"""The node pack's Host check (comfy-nodes/vgac-nodes/host_guard.py), without ComfyUI."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import pytest

PACK = Path(__file__).resolve().parents[2] / "comfy-nodes" / "vgac-nodes"
_spec = importlib.util.spec_from_file_location("vgac_nodes_host_guard", PACK / "host_guard.py")
host_guard = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(host_guard)


def test_this_computer_and_ip_addresses_are_answered():
    for h in ("127.0.0.1:8188", "localhost:8189", "LOCALHOST", "[::1]:8188", "192.168.1.5:8188", "app.localhost:8188", ""):
        assert host_guard.host_allowed(h), h


def test_foreign_names_are_refused():
    # A page whose own name was pointed at 127.0.0.1 after it loaded sends that name as Host.
    for h in ("attacker.example:8188", "127.0.0.1.nip.io:8188", "localhost.attacker.com", "evil", "[bad"):
        assert not host_guard.host_allowed(h), h


def test_the_middleware_refuses_before_the_route():
    web = pytest.importorskip("aiohttp.web")
    test_utils = pytest.importorskip("aiohttp.test_utils")
    app = web.Application()
    host_guard.install(app)
    mw = app.middlewares[-1]
    seen = []

    async def handler(request):
        seen.append(request.host)
        return web.Response(text="ok")

    async def run(host):
        return await mw(test_utils.make_mocked_request("POST", "/prompt", headers={"Host": host}), handler)

    assert asyncio.run(run("attacker.example:8188")).status == 403
    assert asyncio.run(run("127.0.0.1:8188")).status == 200
    assert seen == ["127.0.0.1:8188"]
