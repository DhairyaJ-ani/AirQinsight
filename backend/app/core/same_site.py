"""Only our own pages may change things here: refuses foreign host names, and changes or live streams asked for by another site.

CORS hides an answer from another site but does not stop its request, and a foreign name that points at this machine
(DNS rebinding) gets past CORS altogether. Programs without an ``Origin`` (the drone's Raspberry Pi, curl) are not affected.
"""

from __future__ import annotations

import ipaddress
import os
from urllib.parse import urlsplit

LOCAL = {"localhost", "127.0.0.1", "::1", "testserver"}


def _names(variable: str) -> set[str]:
    return {urlsplit(v if "//" in v else f"//{v}").hostname or "" for v in os.getenv(variable, "").split(",") if v.strip()}


def _is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


class SameSite:
    def __init__(self, app) -> None:
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        headers = {k: v.decode("latin-1") for k, v in scope["headers"] if k in (b"host", b"origin")}
        try:
            host = urlsplit(f"//{headers.get(b'host', '')}").hostname or ""
            origin = urlsplit(headers[b"origin"]).hostname or "null" if b"origin" in headers else None
        except ValueError:  # e.g. "[broken"
            host, origin = "invalid", "null"
        known_host = host in LOCAL | _names("API_HOSTS") or _is_address(host)  # an address cannot be a foreign name in disguise
        changes = scope["type"] == "websocket" or scope["method"] not in ("GET", "HEAD", "OPTIONS")
        known_origin = origin is None or origin == host or origin in LOCAL | _names("FRONTEND_URLS")
        if known_host and (known_origin or not changes):
            return await self.app(scope, receive, send)
        if scope["type"] == "websocket":
            await receive()
            return await send({"type": "websocket.close", "code": 1008})
        body = b'{"detail":"This address or site may not use the API"}'
        await send({"type": "http.response.start", "status": 403, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})
