"""Streamable HTTP transport with the protections a network-reachable server needs.

* **Bearer token**: set ``RAGDIAL_AUTH_TOKEN`` and every request to ``/mcp``
  must send ``Authorization: Bearer <token>`` (constant-time comparison).
* **DNS-rebinding protection**: always on. The ``Host`` and ``Origin`` headers
  must name localhost or a host listed in ``RAGDIAL_ALLOWED_HOSTS``
  (comma-separated, e.g. ``ragdial.internal:*,10.0.0.5:8000``).
* **Safe default**: the server refuses to listen on anything but localhost
  without a token, unless ``--allow-unauthenticated`` is passed explicitly.
* ``GET /health`` answers ``ok`` without auth, for container health checks.
"""

from __future__ import annotations

import hmac
import os

from mcp.server.mcpserver import MCPServer
from mcp.server.transport_security import TransportSecuritySettings

LOOPBACK = ("127.0.0.1", "localhost", "::1", "[::1]")


class HttpConfigError(SystemExit):
    """Startup refused because the HTTP configuration would be unsafe."""


def _allowed_hosts() -> list[str]:
    hosts = ["127.0.0.1:*", "localhost:*", "[::1]:*", "127.0.0.1", "localhost", "[::1]"]
    extra = [h.strip() for h in os.environ.get("RAGDIAL_ALLOWED_HOSTS", "").split(",") if h.strip()]
    return hosts + extra


def security_settings() -> TransportSecuritySettings:
    hosts = _allowed_hosts()
    origins = [f"{scheme}://{h}" for h in hosts for scheme in ("http", "https")]
    return TransportSecuritySettings(enable_dns_rebinding_protection=True, allowed_hosts=hosts,
                                     allowed_origins=origins)


class BearerAuth:
    """Pure-ASGI middleware: reject requests without the right bearer token (``/health`` is open)."""

    def __init__(self, app, token: str) -> None:
        self.app = app
        self._token = token.strip().encode()  # secrets read from files often end in a newline

    def _authorized(self, headers: list[tuple[bytes, bytes]]) -> bool:
        values = [v for k, v in headers if k.lower() == b"authorization"]
        if len(values) != 1:  # none, or ambiguous duplicates a proxy might read differently
            return False
        scheme, _, credential = values[0].strip().partition(b" ")
        return scheme.lower() == b"bearer" and hmac.compare_digest(credential.strip(), self._token)

    async def __call__(self, scope, receive, send) -> None:
        kind = scope["type"]
        if kind == "websocket" or (kind == "http" and scope.get("path") != "/health"):
            if not self._authorized(list(scope.get("headers") or [])):
                if kind == "websocket":
                    await send({"type": "websocket.close", "code": 1008})
                    return
                await send({"type": "http.response.start", "status": 401,
                            "headers": [(b"content-type", b"text/plain"),
                                        (b"www-authenticate", b'Bearer realm="ragdial"')]})
                await send({"type": "http.response.body", "body": b"Missing or invalid bearer token"})
                return
        await self.app(scope, receive, send)


def build_http_app(server: MCPServer, host: str, token: str | None, allow_unauthenticated: bool = False):
    token = (token or "").strip() or None  # a blank token is no token
    if not token and host not in LOOPBACK and not allow_unauthenticated:
        raise HttpConfigError(
            f"Refusing to serve on {host} without authentication. Set RAGDIAL_AUTH_TOKEN (recommended), "
            "or pass --allow-unauthenticated if a proxy in front of this server already authenticates.")
    app = server.streamable_http_app(transport_security=security_settings(), host=host)

    async def health(request):  # noqa: ARG001
        from starlette.responses import PlainTextResponse
        return PlainTextResponse("ok")

    from starlette.routing import Route
    app.router.routes.insert(0, Route("/health", health, methods=["GET"]))
    return BearerAuth(app, token) if token else app


def serve_http(server: MCPServer, host: str, port: int, allow_unauthenticated: bool = False) -> None:
    import uvicorn

    token = os.environ.get("RAGDIAL_AUTH_TOKEN", "").strip() or None
    app = build_http_app(server, host, token, allow_unauthenticated)
    uvicorn.run(app, host=host, port=port, log_level="info")
