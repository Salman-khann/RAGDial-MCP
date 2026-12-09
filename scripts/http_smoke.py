"""Smoke-test a running RAGDial HTTP server, including its security controls.

    python scripts/http_smoke.py http://127.0.0.1:8000 <token> [--outside /some/folder]

Checks: /health is open; /mcp without the token is 401; a forged Host header is
rejected; with the token, tools list and "@sample" ingests; a folder outside the
allowed roots is refused.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import urllib.error
import urllib.request

from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client


def status(url: str, headers: dict[str, str] | None = None, body: bytes | None = None) -> int:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method="POST" if body else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def wait_for_health(base: str, seconds: int = 60) -> None:
    for _ in range(seconds):
        try:
            if status(f"{base}/health") == 200:
                return
        except OSError:
            pass
        time.sleep(1)
    sys.exit("server never became healthy")


async def tool_checks(base: str, token: str, outside: str) -> None:
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    async with Client(streamable_http_client(f"{base}/mcp", http_client=http)) as c:
        names = sorted(t.name for t in (await c.list_tools()).tools)
        assert "ingest_corpus" in names, names
        r = await c.call_tool("ingest_corpus", {"folder_path": "@sample", "corpus_id": "smoke", "replace": True})
        assert not r.is_error, r.content
        print("ok  ingest @sample:", r.structured_content["file_count"], "files")
        r = await c.call_tool("ingest_corpus", {"folder_path": outside})
        assert r.is_error and "outside the allowed folders" in r.content[0].text, r.content
        print("ok  folder outside allowed roots refused")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base", help="e.g. http://127.0.0.1:8000")
    ap.add_argument("token")
    ap.add_argument("--outside", default="/app/sample_data/corpus",
                    help="A folder that exists on the server but is outside RAGDIAL_ALLOWED_ROOTS")
    args = ap.parse_args()
    base = args.base.rstrip("/")

    wait_for_health(base)
    print("ok  /health")
    init = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}).encode()
    hdrs = {"content-type": "application/json", "accept": "application/json, text/event-stream"}
    code = status(f"{base}/mcp", hdrs, init)
    assert code == 401, f"no token: expected 401, got {code}"
    print("ok  no token -> 401")
    code = status(f"{base}/mcp", hdrs | {"authorization": "Bearer wrong"}, init)
    assert code == 401, f"wrong token: expected 401, got {code}"
    print("ok  wrong token -> 401")
    code = status(f"{base}/mcp", hdrs | {"authorization": f"Bearer {args.token}", "host": "evil.example"}, init)
    assert code in (400, 403, 421), f"forged Host: expected rejection, got {code}"
    print(f"ok  forged Host header -> {code}")
    asyncio.run(tool_checks(base, args.token, args.outside))
    print("all HTTP security checks passed")


if __name__ == "__main__":
    main()
