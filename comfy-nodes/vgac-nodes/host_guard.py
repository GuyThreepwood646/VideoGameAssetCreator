# Copyright (C) 2026 Runtime Forge LLC
#
# This program is free software: you can redistribute it and/or modify it under the terms of the GNU General Public
# License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later
# version.
#
# This program is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied
# warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.
# You should have received a copy of the GNU General Public License along with this program. If not, see
# <https://www.gnu.org/licenses/>.

"""Refuse requests to this ComfyUI whose Host header is a foreign name.

ComfyUI's own origin check only acts when Host is a loopback name. A web page whose name is pointed at 127.0.0.1
after it loads (DNS rebinding) sends Host = its own name, so that check passes it and the page could queue any
workflow. A Host that is localhost or an IP address is kept, so the app, the ComfyUI page and a ComfyUI the person
opened to their own network all keep working.
"""
import ipaddress
from urllib.parse import urlsplit


def host_allowed(host):
    """True for a Host header naming localhost or an IP address (with or without a port); False for any other name."""
    if not host:
        return True  # HTTP/1.0 clients send none; a browser always does
    try:
        name = urlsplit("//" + host.strip()).hostname
    except ValueError:
        return False
    if not name:
        return False
    if name == "localhost" or name.endswith(".localhost"):
        return True
    try:
        ipaddress.ip_address(name)
    except ValueError:
        return False
    return True


def install(app):
    """Add the check in front of every route of the aiohttp app (before it starts serving)."""
    from aiohttp import web

    @web.middleware
    async def vgac_host_guard(request, handler):
        if not host_allowed(request.headers.get("Host", "")):
            return web.Response(status=403, text="This ComfyUI only answers requests addressed to this computer.")
        return await handler(request)

    app.middlewares.append(vgac_host_guard)
